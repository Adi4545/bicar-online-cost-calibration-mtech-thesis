#!/usr/bin/env python3
"""Build lgbm_controller.ipynb. Writes only inside this folder. Existing repos are read-only."""
from __future__ import annotations

import hashlib
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
OUT = HERE / "lgbm_controller.ipynb"

# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
MD_TITLE = r"""# LightGBM spend forecast inside the BiCaR budget controller

**File to open in Colab:** `lgbm_controller.ipynb`

This notebook tests whether a LightGBM remaining-spend forecast improves the BiCaR budget controller when the **hard cap and pacing layers stay in place**. It does not modify any existing repository, omega directory, or other `bicar_final` result folder.

**Harness reused (read-only, not re-invented):** `omega85_colab_FINAL.ipynb` / `omega85_pacer_fix` / `matched_step_check.ipynb` / `bpr_combined_experiment.ipynb`.

- Router score: \(\hat q - \lambda \hat c / bscale\), with \(bscale = b - \mathrm{mean}(\min \hat c)\).
- Dual / pressure update of the current controller: \(\lambda \leftarrow \mathrm{clip}(\lambda + \eta(c_{\mathrm{obs}} - b)/bscale,\ 0,\ 200)\), **\(\eta = 0.08\)**.
- Per-model EWMA cost calibration, \(\beta = 0.10\), ratio and multiplier clipped to \([0.1, 10]\), predict-then-reveal.
- Quality: lexical ExtraTrees (`n_estimators=100`, `min_samples_leaf=8`) on 8 lexical features + 32-d SVD of a 1–2 gram TF-IDF (1000 features), standardised.
- Cost: val-selected RidgeCV on log-cost (`alphas = logspace(-1, 4, 20)`), same leakage-free views.
- xRouteBench-Generic (pinned revision `ea4b6e1b29d9a734f55f0a637baf326bad6aa681`), budget grid `BFS = [0.10, 0.20, 0.35, 0.50, 0.70]`, \(b = c_{\min} + bf(c_{\max}-c_{\min})\) from **forecast** costs (ex ante).
- 4× shock: the “up” set of `train_shock` (top-4 quality/cost efficiency models on **source train** only, as in the xRouteBench omega85 call with `up_k=4, up_m=4.0`). The 0.25× down-set of that function is **not** applied; the pre-registered condition is a 4× shock only. The chosen model names are written to `preregistration.json` before any held-out score.

**Controllers** (every one uses the same per-model EWMA calibrator):

| id | controller |
|---|---|
| C0 | current dual update, \(\eta=0.08\) |
| C1 | pacing: \(\lambda\) is updated from spent-so-far vs `budget × fraction of requests done` |
| C2 | C1 + hard cap: only models with \(\hat c_{\mathrm{cal}}(1+\mathrm{margin})\) fitting the remaining budget; else cheapest fitting, else refuse (\(q=0,c=0\)) |
| C3 | C2 + LightGBM forecast of remaining-stream average cost (pre-call features only), used to set \(\lambda\) / the spend target |
| C4 | C2 with \(\eta\) chosen on source validation (same cap / margin as C2) |

**Splits.** Settings are fit and selected on SOURCE domains only. Held-out domains are touched only after `preregistration.json` is written. The domain split is locked below (alphabetical, every third domain held out). It is **not** the 13-fold LODO of omega85; it is a single frozen source / held-out split so that one setting vector can be pre-registered before test.

**Pass rule for C3** (frozen in `preregistration.json` before test):

1. Quality is not significantly worse than C2: the 95% paired-bootstrap CI of the matched-spend quality difference (C3 − C2, percentage points), with domains as the unit and the two scenarios averaged inside each domain, has `ci_lo ≥ 0`.
2. C3 improves matched-spend quality by a pre-declared margin of **+0.50 pp** (point estimate, averaged over held-out domains and both scenarios).
3. Overrun rates are no higher than C2: the fraction of cells (domain × budget × scenario) with spend/budget > 100%, and the fraction with spend/budget > 105%, are both ≤ the corresponding C2 rates.

If a required CI cannot be computed, C3 is not promoted. A `QUICK` or `SMOKE` run is a sanity check — **do not quote its verdict**.

**Caveats.** Costs are token × list price, not invoices. The 4× shock is simulated. The hard cap is only guaranteed when the pre-call bound is not far too low; after an unseen 4× jump the cap can still overshoot until EWMA catches up. One traffic family (xRouteBench-Generic). Quality and cost forecasters are frozen; they do not see the shock.
"""

MD_RUN = r"""## How to run (you run it yourself)

1. Open `lgbm_controller.ipynb` in Google Colab. A **CPU** runtime is enough (no GPU, no neural net).
2. In the first code cell, set `MODE`:
   - `SMOKE` — synthetic data, no download. About 30–60 seconds. Sanity only.
   - `QUICK` — real xRouteBench, subsampled rows, smaller trees. About 3–8 minutes on CPU (plus download on the first run). **Do not quote its verdict.**
   - `MAIN` — the recommended run. About 15–30 minutes on a Colab CPU (first-time data download can add a few minutes).
3. Click Run all. There are no paid API calls. xRouteBench is downloaded from Hugging Face (pinned revision) unless you point `XRB_DATA_DIR` at an existing copy of `xrb_train.parquet`, `xrb_test.parquet`, `xrb_cands.parquet`.
4. At the end you get `lgbm_controller_results_<MODE>.zip`. Upload that zip (it includes `preregistration.json`, curves, bootstrap CIs, and `VERDICT.txt`).
"""

# ---------------------------------------------------------------------------
# Code cells
# ---------------------------------------------------------------------------
C_CONFIG = r'''# Cell 0: mode, packages, output folder
import hashlib, json, math, os, platform, re, subprocess, sys, time, unicodedata, urllib.request, zipfile, zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MODE = os.environ.get("BICAR_LGBM_MODE", "MAIN")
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
from sklearn.preprocessing import StandardScaler

IN_COLAB = "google.colab" in sys.modules
_here = Path.cwd()
_default_out = Path("/content") / f"lgbm_controller_results_{MODE}" if IN_COLAB else (
    Path("/workspace/bicar_final/lgbm_controller") / f"results_{MODE}"
    if Path("/workspace/bicar_final/lgbm_controller").is_dir()
    else _here / f"lgbm_controller_results_{MODE}"
)
OUT_DIR = Path(os.environ.get("BICAR_LGBM_OUT_DIR", str(_default_out)))
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = Path(os.environ.get("XRB_DATA_DIR", str(_here / "omega_model_search" / "data")))

# ----- locked protocol constants (also written to preregistration.json) -----
SEED = 707
BFS_MAIN = [0.10, 0.20, 0.35, 0.50, 0.70]
ETA0 = 0.08
EWMA_BETA = 0.10
LAM_MAX = 200.0
RATIO_CLIP = (0.1, 10.0)
MULT_CLIP = (0.1, 10.0)
XRB_REV = "ea4b6e1b29d9a734f55f0a637baf326bad6aa681"
ALL_DOMAINS_ALPHA = [
    "aime_2020_2024", "arc_challenge", "boolq", "commonsense_qa", "gsm8k",
    "hellaswag", "human_eval", "math", "mbpp", "mmlu", "mmlu_pro", "openbook_qa", "squad",
]
# Every third domain alphabetically is held out (locked, not result-driven).
HELD_OUT_DOMAINS = [ALL_DOMAINS_ALPHA[i] for i in range(0, len(ALL_DOMAINS_ALPHA), 3)]
SOURCE_DOMAINS = [d for d in ALL_DOMAINS_ALPHA if d not in HELD_OUT_DOMAINS]
QUALITY_MARGIN_PP = 0.50
NONINFERIOR_SLACK_PP = 0.0
N_BOOT_MAIN = 10_000
SHOCK_UP_K, SHOCK_UP_M = 4, 4.0
ETA_GRID = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.08, 0.12, 0.20]
MARGIN_GRID = [0.0, 0.05, 0.10, 0.20]
GAMMA_GRID = [0.5, 1.0, 2.0]
LGBM_GRID = [
    {"n_estimators": 50, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 20, "max_depth": 6},
    {"n_estimators": 100, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20, "max_depth": 6},
    {"n_estimators": 100, "learning_rate": 0.10, "num_leaves": 15, "min_child_samples": 20, "max_depth": 6},
]
ET_PARAMS = dict(n_estimators=100, min_samples_leaf=8, n_jobs=-1, random_state=SEED)
TFIDF_KW = dict(max_features=1000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
SVD_DIM = 32
VAL_FRAC = 0.25

if MODE == "SMOKE":
    BFS, N_BOOT, ET_PARAMS = [0.20, 0.50], 200, dict(n_estimators=20, min_samples_leaf=2, n_jobs=-1, random_state=SEED)
    TFIDF_KW, SVD_DIM = dict(max_features=80, ngram_range=(1, 2), sublinear_tf=True, min_df=1), 8
    ETA_GRID, MARGIN_GRID, GAMMA_GRID = [0.08], [0.10], [1.0]
    LGBM_GRID = [{"n_estimators": 10, "learning_rate": 0.10, "num_leaves": 8, "min_child_samples": 5, "max_depth": 3}]
elif MODE == "QUICK":
    BFS, N_BOOT = [0.20, 0.35, 0.50], 1000
    ET_PARAMS = dict(n_estimators=40, min_samples_leaf=8, n_jobs=-1, random_state=SEED)
    ETA_GRID, MARGIN_GRID, GAMMA_GRID = [0.02, 0.08, 0.20], [0.05, 0.10], [1.0, 2.0]
    LGBM_GRID = LGBM_GRID[:2]
else:
    BFS, N_BOOT = list(BFS_MAIN), N_BOOT_MAIN

PRETEST_DONE = False
print(f"MODE={MODE} python={platform.python_version()} out={OUT_DIR}")
print("SOURCE", SOURCE_DOMAINS)
print("HELD_OUT", HELD_OUT_DOMAINS)
'''

C_HARNESS = r'''# Cell 1: reused harness pieces, controllers, self-tests (no data, no test scores)
def _canon(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s or "")).strip())

def _sha256_text(s: str) -> str:
    return hashlib.sha256(_canon(s).encode("utf-8")).hexdigest()

def _download_cached(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "bicar-lgbm-controller"})
        with urllib.request.urlopen(req, timeout=120) as r:
            dest.write_bytes(r.read())
    return dest

def split_seed(dom: str) -> int:
    return 707 + zlib.crc32(dom.encode("utf-8")) % 1000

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

def train_shock_up(Q_tr: np.ndarray, C_tr: np.ndarray, up_k: int = 4, up_m: float = 4.0) -> np.ndarray:
    """'up' set of omega85 train_shock (top-k efficiency). Down-set omitted: this experiment is 4x only."""
    eff = np.mean(Q_tr, axis=0) / np.maximum(np.mean(C_tr, axis=0), 1e-12)
    up = np.argsort(-eff)[:up_k].tolist()
    mult = np.ones(Q_tr.shape[1])
    for i in up:
        mult[i] = up_m
    return mult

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

# ---- C0 reference: bit-compatible with omega85 run_minimal_router(..., calibrator_mode="ewma_pm") ----
def run_minimal_router_ewma(q_hat, c_hat, c_true, q_true, target_avg_budget, eta=0.08, ewma_beta=0.10):
    """Copied from omega85 run_minimal_router with calibrator_mode='ewma_pm'."""
    n, M = q_hat.shape
    bscale = max(target_avg_budget - float(np.mean(np.min(c_hat, axis=1))), 1e-9)
    lam = 0.0
    mult = np.ones(M)
    qs, cs = np.empty(n), np.empty(n)
    for t in range(n):
        c_adj = np.maximum(c_hat[t] * mult, 1e-12)
        m = int(np.argmax(q_hat[t] - lam * c_adj / bscale))
        c_obs = float(c_true[t, m]); qs[t], cs[t] = float(q_true[t, m]), c_obs
        ratio = float(np.clip(c_obs / max(float(c_hat[t, m]), 1e-12), 0.1, 10.0))
        mult[m] = float(np.clip((1.0 - ewma_beta) * mult[m] + ewma_beta * ratio, 0.1, 10.0))
        lam = float(np.clip(lam + eta * (c_obs - target_avg_budget) / bscale, 0.0, 200.0))
    br = float(np.mean(cs) / max(target_avg_budget, 1e-12))
    return {"mean_quality": float(np.mean(qs)), "mean_cost": float(np.mean(cs)), "budget_ratio": br,
            "overrun_gt_105": bool(br > 1.05), "overrun_gt_100": bool(br > 1.0)}

FEAT_NAMES = [
    "progress", "remaining_frac", "spent_frac", "remain_allow",
    "recent_bill_mean", "recent_bill_ewma",
    "mean_c_hat", "min_c_hat", "max_c_hat", "std_c_hat",
    "mean_q_hat", "min_q_hat", "max_q_hat",
    "mean_c_est", "min_c_est",
]
N_LEX = 8
FEAT_DIM = len(FEAT_NAMES) + N_LEX

def pack_features(t, n, spent, B_total, rec_bills, rec_ewma, c_hat_t, q_hat_t, c_est, lex_t) -> np.ndarray:
    rem = max(n - t, 1)
    rb = rec_bills[-5:] if rec_bills else []
    x = np.zeros(FEAT_DIM, dtype=np.float32)
    x[0] = t / max(n, 1)
    x[1] = rem / max(n, 1)
    x[2] = spent / max(B_total, 1e-12)
    x[3] = (B_total - spent) / rem
    x[4] = float(np.mean(rb)) if rb else 0.0
    x[5] = rec_ewma
    x[6] = float(np.mean(c_hat_t)); x[7] = float(np.min(c_hat_t)); x[8] = float(np.max(c_hat_t))
    x[9] = float(np.std(c_hat_t))
    x[10] = float(np.mean(q_hat_t)); x[11] = float(np.min(q_hat_t)); x[12] = float(np.max(q_hat_t))
    x[13] = float(np.mean(c_est)); x[14] = float(np.min(c_est))
    x[15:] = lex_t
    return x

def route_controller(q_hat, c_hat, c_true, q_true, b, controller, eta=ETA0, margin=0.10,
                     gamma=1.0, lgbm=None, lex=None, collect=False):
    """Online router. C0 matches run_minimal_router_ewma. C1 pacing; C2/C4 add a hard cap; C3 adds LGBM."""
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
    rec_bills: List[float] = []
    rec_ewma = 0.0
    feats, y_remain = [], []
    use_cap = controller in ("C2", "C3", "C4")
    use_pace = controller in ("C1", "C2", "C3", "C4")
    use_lgbm = controller == "C3" and lgbm is not None
    if lex is None:
        lex = np.zeros((n, N_LEX), dtype=np.float32)
    for t in range(n):
        c_est = np.maximum(c_hat[t] * mult, 1e-12)
        x_t = pack_features(t, n, spent, B_total, rec_bills, rec_ewma, c_hat[t], q_hat[t], c_est, lex[t])
        if collect:
            feats.append(x_t)
            y_remain.append(float(np.mean(c_true[t:])))
        if use_lgbm:
            pred = float(lgbm.predict(x_t.reshape(1, -1))[0])
            desired = (B_total - spent) / max(n - t, 1)
            lam = float(np.clip(lam + gamma * eta * (pred - desired) / bscale, 0.0, LAM_MAX))
        m = int(np.argmax(q_hat[t] - lam * c_est / bscale))
        refused = False
        if use_cap:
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
            ewma_step(mult, m, c_obs, c_hat[t, m], EWMA_BETA)
            rec_bills.append(c_obs)
            rec_ewma = c_obs if rec_ewma == 0.0 else (0.3 * c_obs + 0.7 * rec_ewma)
        if use_pace:
            frac = (t + 1) / n
            lam = float(np.clip(lam + eta * (spent - B_total * frac) / (bscale * n), 0.0, LAM_MAX))
        else:
            lam = float(np.clip(lam + eta * (c_obs - b) / bscale, 0.0, LAM_MAX))
    br = float(np.mean(cs) / max(b, 1e-12))
    out = {"mean_quality": float(np.mean(qs)), "mean_cost": float(np.mean(cs)), "budget_ratio": br,
           "overrun_gt_105": bool(br > 1.05), "overrun_gt_100": bool(br > 1.0),
           "refusal_rate": n_ref / n, "fallback_rate": n_fb / n, "spent": spent, "B_total": B_total}
    if collect:
        out["feat"] = np.vstack(feats) if feats else np.zeros((0, FEAT_DIM), np.float32)
        out["y"] = np.asarray(y_remain, float)
    return out

def boot_ci(vals, n_boot, seed, alpha=0.05):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    n = v.size
    idx = rng.integers(0, n, size=(n_boot, n))
    stats = v[idx].mean(axis=1)
    lo, hi = np.quantile(stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n": int(n)}

# ----- self-tests (synthetic; run before any real data) -----
rng = np.random.default_rng(0)
n, M = 40, 3
qh = rng.random((n, M))
ch = rng.uniform(0.5, 2.0, (n, M))
qt = qh; ct = ch.copy()
b = float(np.mean(ct))
r0 = route_controller(qh, ch, ct, qt, b, "C0", eta=0.08)
rref = run_minimal_router_ewma(qh, ch, ct, qt, b, eta=0.08, ewma_beta=0.10)
assert abs(r0["mean_quality"] - rref["mean_quality"]) < 1e-12, (r0, rref)
assert abs(r0["mean_cost"] - rref["mean_cost"]) < 1e-12
assert abs(r0["budget_ratio"] - rref["budget_ratio"]) < 1e-12
r2 = route_controller(qh, ch, ct, qt, b, "C2", eta=0.08, margin=0.0)
assert r2["spent"] <= r2["B_total"] * (1 + 1e-12) + 1e-15, r2
# underestimated forecasts: cap may overshoot (documented caveat)
r2u = route_controller(qh, ch * 0.25, ct, qt, b, "C2", eta=0.08, margin=0.10)
# pacing should not crash; C1 defined
r1 = route_controller(qh, ch, ct, qt, b * 0.5, "C1", eta=0.08)
assert r1["budget_ratio"] >= 0
# C3 with a dummy constant predictor
class _K:
    def predict(self, X):
        return np.full(len(X), float(np.mean(ct)))
r3 = route_controller(qh, ch, ct, qt, b, "C3", eta=0.08, margin=0.10, gamma=1.0, lgbm=_K(), lex=np.zeros((n, N_LEX)))
assert "mean_quality" in r3
print("G1 self-tests OK: C0 bit-matches omega85 EWMA router; C2 cap holds when c_hat = c_true;")
print("  underestimate can still overshoot (caveat); C1/C3 run.")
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
    """Tiny smoke stream with the same column contract. Not a result."""
    rng = np.random.default_rng(SEED)
    models = tuple(f"synth_model_{i}" for i in range(n_models))
    src = ["src_a", "src_b"]
    held = ["held_a", "held_b"]
    rows = []
    for dom in src + held:
        for i in range(n_per):
            prompt = f"{dom} question {i}: " + "compute " * (3 + i % 5) + ("def f():\n return 1" if i % 4 == 0 else "what is 2+2?")
            rec = {"prompt": prompt, "domain": dom, "official_split": "train" if i < n_per * 3 // 4 else "test"}
            base_q = 0.4 + 0.1 * (i % 5) / 5.0
            for j, m in enumerate(models):
                rec[f"score__{m}"] = float(np.clip(base_q + 0.15 * j + 0.05 * rng.normal(), 0, 1))
                rec[f"cost__{m}"] = float((0.4 + 0.7 * j) * (1.0 + 0.15 * rng.normal()) * (1.0 + 0.2 * (i % 7) / 7.0))
                rec[f"cost__{m}"] = max(rec[f"cost__{m}"], 0.05)
            rows.append(rec)
    wide = pd.DataFrame(rows)
    return wide, models

if MODE == "SMOKE":
    xrb_df, xrb_models = make_synthetic()
    source_domains = ["src_a", "src_b"]
    held_domains = ["held_a", "held_b"]
else:
    xrb_df, xrb_models = load_xroutebench_generic(DATA_DIR)
    present = set(xrb_df["domain"].astype(str).unique())
    missing = [d for d in ALL_DOMAINS_ALPHA if d not in present]
    if missing:
        print("WARNING: locked domain list has names not in the file:", missing)
    source_domains = [d for d in SOURCE_DOMAINS if d in present]
    held_domains = [d for d in HELD_OUT_DOMAINS if d in present]
    assert source_domains and held_domains, ("empty split", present)

if MODE == "QUICK":
    # subsample each domain (first 150 rows in file order, then still permuted at eval with split_seed)
    cap = 150
    xrb_df = pd.concat([g.iloc[:cap] for _, g in xrb_df.groupby("domain")], ignore_index=True)

score_cols = [f"score__{m}" for m in xrb_models]
cost_cols = [f"cost__{m}" for m in xrb_models]
Q_all = xrb_df[score_cols].to_numpy(float)
C_all = xrb_df[cost_cols].to_numpy(float)
doms = xrb_df["domain"].astype(str).to_numpy()
prompts = xrb_df["prompt"].astype(str).tolist()
print(f"rows={len(xrb_df)} models={len(xrb_models)} source={source_domains} held={held_domains}")
'''

C_FIT = r'''# Cell 3: source-only fit and validation selection; write preregistration BEFORE any held-out score
src_idx = np.where(np.isin(doms, source_domains))[0]
assert src_idx.size > 20, src_idx.size
tr_rel, va_rel = safe_split(doms[src_idx], VAL_FRAC, SEED)
tr, va = src_idx[tr_rel], src_idx[va_rel]
print(f"source train={len(tr)} val={len(va)}")

lex_all = extract_lexical(prompts)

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
    sc_lex = StandardScaler().fit(lex_all[tr])
    sc_tf = StandardScaler().fit(stack(tr))
    views = {
        "lex_tr": sc_lex.transform(lex_all[tr]).astype(np.float32),
        "lex_va": sc_lex.transform(lex_all[va]).astype(np.float32),
        "tf_tr": sc_tf.transform(stack(tr)).astype(np.float32),
        "tf_va": sc_tf.transform(stack(va)).astype(np.float32),
        "te_lex": [sc_lex.transform(lex_all[idx]).astype(np.float32) for idx in te_list],
        "te_tf": [sc_tf.transform(stack(idx)).astype(np.float32) for idx in te_list],
        "sc_lex": sc_lex, "sc_tf": sc_tf, "vec": vec, "svd": svd,
    }
    return views

# Views are built on source train/val only. Held-out prompts are not transformed until after preregistration.
views = build_tf_views(tr, va, [])

# quality: ExtraTrees on tf (lex + SVD), multi-output, source train only
et = ExtraTreesRegressor(**ET_PARAMS).fit(views["tf_tr"], Q_all[tr])
q_va = et.predict(views["tf_va"])

# log-cost: val-selected RidgeCV on lex vs tf (omega85 idea, lexical views only — no embeddings)
lc_tr = np.log(np.maximum(C_all[tr], 1e-12))
lc_va = np.log(np.maximum(C_all[va], 1e-12))
cands_cost = {}
for name, Xtr, Xva in (
    ("lex", views["lex_tr"], views["lex_va"]),
    ("tf", views["tf_tr"], views["tf_va"]),
):
    ridge = RidgeCV(alphas=np.logspace(-1, 4, 20)).fit(Xtr, lc_tr)
    pred_va = ridge.predict(Xva)
    mse = float(np.mean((pred_va - lc_va) ** 2))
    cands_cost[name] = (mse, ridge, pred_va)
best_cost = min(cands_cost, key=lambda k: cands_cost[k][0])
_, cost_model, cost_va_log = cands_cost[best_cost]
c_va = np.exp(cost_va_log)
print(f"cost view={best_cost} val_logMSE={cands_cost[best_cost][0]:.4f}  q_val_RMSE={np.sqrt(np.mean((q_va-Q_all[va])**2)):.4f}")

# 4x shock models: pre-test, source train only
up_k = min(SHOCK_UP_K, Q_all.shape[1])
shock_mult = train_shock_up(Q_all[tr], C_all[tr], up_k=up_k, up_m=SHOCK_UP_M)
affected = [xrb_models[i] for i, v in enumerate(shock_mult) if v != 1.0]
print("4x affected models (source train, train_shock up-set):", affected, shock_mult)

def permute_domain(idx, domain):
    rng = np.random.default_rng(split_seed(str(domain)))
    return idx[rng.permutation(len(idx))]

def _features_for(idx):
    sv = views["svd"].transform(views["vec"].transform([prompts[i] for i in idx])).astype(np.float32)
    stacked = np.hstack([lex_all[idx], sv])
    Xtf = views["sc_tf"].transform(stacked)
    Xlex = views["sc_lex"].transform(lex_all[idx])
    return Xlex, Xtf

def eval_stream(idx, domain, shocked: bool):
    ev = permute_domain(idx, domain)
    Xlex, Xtf = _features_for(ev)
    qh = et.predict(Xtf)
    ch = np.exp(cost_model.predict(Xlex if best_cost == "lex" else Xtf))
    qt, ct = Q_all[ev], C_all[ev].copy()
    if shocked:
        ct = ct * shock_mult[None, :]
    lex = lex_all[ev]
    return qh, ch, ct, qt, lex, ev

def run_suite(idx, domain, controller, eta, margin, gamma=1.0, lgbm=None, collect=False, shocks=None):
    shocks = [("stationary", False), ("shock_4x", True)] if shocks is None else shocks
    rows = []
    bags = []
    qh_s, ch_s, ct_s, qt_s, lex_s, ev = eval_stream(idx, domain, shocked=False)
    bmap = ex_ante_grid(ch_s)  # same budget grid for both conditions (ex ante, unshocked forecasts)
    for sc_name, shocked in shocks:
        if shocked:
            qh, ch, ct, qt, lex, ev2 = eval_stream(idx, domain, shocked=True)
        else:
            qh, ch, ct, qt, lex, ev2 = qh_s, ch_s, ct_s, qt_s, lex_s, ev
        for bf, b in bmap.items():
            r = route_controller(qh, ch, ct, qt, b, controller, eta=eta, margin=margin,
                                 gamma=gamma, lgbm=lgbm, lex=lex, collect=collect)
            row = {"domain": str(domain), "scenario": sc_name, "bf": bf, "budget": b,
                   "controller": controller, "eta": eta, "margin": margin, "gamma": gamma,
                   "mean_quality": r["mean_quality"], "mean_quality_pp": r["mean_quality"] * 100.0,
                   "mean_cost": r["mean_cost"], "budget_ratio": r["budget_ratio"],
                   "overrun_gt_100": int(r["overrun_gt_100"]), "overrun_gt_105": int(r["overrun_gt_105"]),
                   "refusal_rate": r["refusal_rate"], "fallback_rate": r["fallback_rate"], "n_eval": len(ev2)}
            rows.append(row)
            if collect:
                bags.append(r)
    return rows, bags

# ----- select margin on C2, eta=0.08, source val, both conditions -----
va_by_dom = {d: va[doms[va] == d] for d in source_domains}
va_by_dom = {d: ix for d, ix in va_by_dom.items() if len(ix) >= 8}
assert va_by_dom, "source val too small"

def summarise(rows):
    df = pd.DataFrame(rows)
    return {
        "mean_quality": float(df["mean_quality"].mean()),
        "overrun_100": float(df["overrun_gt_100"].mean()),
        "overrun_105": float(df["overrun_gt_105"].mean()),
        "mean_ratio": float(df["budget_ratio"].mean()),
        "n": len(df),
    }

margin_table = []
for marg in MARGIN_GRID:
    rows = []
    for d, ix in va_by_dom.items():
        rows += run_suite(ix, d, "C2", eta=ETA0, margin=marg)[0]
    s = summarise(rows); s["margin"] = marg
    margin_table.append(s)
    print(f"  val margin={marg:.2f}  q={s['mean_quality']:.4f}  ov105={s['overrun_105']:.3f}  ratio={s['mean_ratio']:.3f}")

def pick_margin(tab):
    z = [t for t in tab if t["overrun_105"] <= 0.0]
    if z:
        pool = sorted(z, key=lambda t: (-t["mean_quality"], t["margin"]))
    else:
        pool = sorted(tab, key=lambda t: (t["overrun_105"], -t["mean_quality"], t["margin"]))
    return pool[0]["margin"]

chosen_margin = pick_margin(margin_table)
print("chosen margin", chosen_margin)

# ----- C4 eta sweep on C2 + chosen margin -----
eta_table = []
for eta in ETA_GRID:
    rows = []
    for d, ix in va_by_dom.items():
        rows += run_suite(ix, d, "C4", eta=eta, margin=chosen_margin)[0]
    s = summarise(rows); s["eta"] = eta
    eta_table.append(s)
    print(f"  val eta={eta}  q={s['mean_quality']:.4f}  ov105={s['overrun_105']:.3f}  ratio={s['mean_ratio']:.3f}")
feas = [t for t in eta_table if t["mean_ratio"] <= 1.05]
chosen_eta_c4 = float(max(feas, key=lambda t: t["mean_quality"])["eta"] if feas else min(eta_table, key=lambda t: t["mean_ratio"])["eta"])
print("chosen C4 eta", chosen_eta_c4)

# ----- LightGBM: logs from C2 (eta=0.08, chosen margin) on source val -----
X_list, y_list, dom_list = [], [], []
for d, ix in va_by_dom.items():
    _, bags = run_suite(ix, d, "C2", eta=ETA0, margin=chosen_margin, collect=True)
    for r in bags:
        X_list.append(r["feat"]); y_list.append(r["y"]); dom_list.append(np.array([d] * len(r["y"])))
X_lg = np.vstack(X_list); y_lg = np.concatenate(y_list); d_lg = np.concatenate(dom_list)
# forecast RMSE: leave one source-val domain out
lgbm_table = []
for cfg in LGBM_GRID:
    rmses = []
    for left in sorted(va_by_dom):
        trm = d_lg != left; tem = d_lg == left
        if trm.sum() < 10 or tem.sum() < 5:
            continue
        m = LGBMRegressor(objective="regression", verbosity=-1, random_state=SEED, **cfg)
        m.fit(X_lg[trm], y_lg[trm])
        pred = m.predict(X_lg[tem])
        rmses.append(float(np.sqrt(np.mean((pred - y_lg[tem]) ** 2))))
    rec = dict(cfg); rec["rmse"] = float(np.mean(rmses)) if rmses else np.inf
    lgbm_table.append(rec)
    print(f"  lgbm {cfg} rmse={rec['rmse']:.5f}")
best_lgbm_cfg = dict(min(lgbm_table, key=lambda t: t["rmse"]))
best_lgbm_cfg.pop("rmse", None)
lgbm_final = LGBMRegressor(objective="regression", verbosity=-1, random_state=SEED, **best_lgbm_cfg)
lgbm_final.fit(X_lg, y_lg)
print("chosen LGBM", best_lgbm_cfg)

# ----- gamma on C3, source val -----
gamma_table = []
for g in GAMMA_GRID:
    rows = []
    for d, ix in va_by_dom.items():
        rows += run_suite(ix, d, "C3", eta=ETA0, margin=chosen_margin, gamma=g, lgbm=lgbm_final)[0]
    s = summarise(rows); s["gamma"] = g
    gamma_table.append(s)
    print(f"  val gamma={g}  q={s['mean_quality']:.4f}  ov105={s['overrun_105']:.3f}  ratio={s['mean_ratio']:.3f}")
# prefer no higher ov105 than C2-at-chosen-margin, then higher quality
c2_ref = next(t for t in margin_table if t["margin"] == chosen_margin)
feas_g = [t for t in gamma_table if t["overrun_105"] <= c2_ref["overrun_105"] + 1e-15]
pool_g = feas_g if feas_g else gamma_table
chosen_gamma = float(max(pool_g, key=lambda t: t["mean_quality"])["gamma"])
print("chosen gamma", chosen_gamma)

# ----- write preregistration BEFORE held-out test -----
protocol = {
    "experiment": "lgbm_controller",
    "mode": MODE,
    "seed": SEED,
    "split_seed_rule": "707 + zlib.crc32(domain) % 1000",
    "source_domains": list(source_domains),
    "held_out_domains": list(held_domains),
    "domain_split_rule": "alphabetical every-third held out, locked in notebook constants (SMOKE uses synthetic names)",
    "bfs": list(BFS),
    "eta0": ETA0,
    "ewma_beta": EWMA_BETA,
    "shock": {"rule": "train_shock up-set only, source train, up_k models at 4x; down-set not applied",
              "up_k": int(up_k), "up_m": SHOCK_UP_M,
              "affected_models": list(affected),
              "multipliers": {xrb_models[i]: float(shock_mult[i]) for i in range(len(xrb_models))}},
    "predictors": {"quality": "ExtraTrees on lex+TFIDF-SVD, source train",
                   "cost_view": best_cost,
                   "cost": "RidgeCV log-cost, val-selected lex vs tf, source train",
                   "et_params": {k: int(v) if k != "n_jobs" else v for k, v in ET_PARAMS.items()}},
    "selected_on_source_val_only": {
        "margin": float(chosen_margin),
        "eta_c4": float(chosen_eta_c4),
        "lgbm": best_lgbm_cfg,
        "gamma": float(chosen_gamma),
        "margin_table": margin_table,
        "eta_table": eta_table,
        "lgbm_table": lgbm_table,
        "gamma_table": gamma_table,
    },
    "pass_rule": {
        "quality_margin_pp": QUALITY_MARGIN_PP,
        "noninferior_slack_pp": NONINFERIOR_SLACK_PP,
        "c3_promoted_only_if": [
            "matched-spend quality point estimate (C3-C2), mean over held-out domains and both scenarios, >= +0.50 pp",
            "95% paired bootstrap CI (units: domain, averaging the two scenarios) of that difference has ci_lo >= -noninferior_slack (0.0 pp): not significantly worse",
            "overrun rate spend/budget>1.00 and >1.05, cells=domain x budget x scenario, are both <= C2",
        ],
        "n_boot": int(N_BOOT),
        "bootstrap_seed": 20261130,
        "matched_spend": "omega85 common_interval_dq on the budget-factor quality-cost curve, per domain x scenario",
    },
    "controllers": {
        "C0": "eta=0.08 dual update lam += eta*(c_obs-b)/bscale, per-model EWMA",
        "C1": "pacing lam += eta*(spent - B_total*frac)/(bscale*n), per-model EWMA",
        "C2": "C1 + hard cap calibrated_cost*(1+margin) vs remaining budget; cheapest fitting / refuse",
        "C3": "C2 + LGBM remaining-stream mean cost (policy-independent target: mean true cost of remaining requests over models, logged under C2); lam also += gamma*eta*(pred-desired)/bscale",
        "C4": "C2 with validation-chosen eta, same margin",
    },
    "harness": "omega85_colab_FINAL / omega85_pacer_fix / matched_step_check / bpr_combined_experiment",
    "target_definition": "y[t] = mean of true costs over remaining requests and all models (policy-independent remaining-stream average)",
    "features": FEAT_NAMES + [f"lex_{i}" for i in range(N_LEX)],
    "caveats": [
        "token x list-price costs, not invoices",
        "simulated 4x shock",
        "hard cap can overshoot if the pre-call bound is far too low (e.g. right after an unseen jump)",
        "single family xRouteBench-Generic; held-out domains were previously used in earlier research",
        "QUICK/SMOKE verdicts are not results",
    ],
}
prereg_path = OUT_DIR / "preregistration.json"
prereg_path.write_text(json.dumps(protocol, indent=2, sort_keys=False))
PREREG_SHA = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
(OUT_DIR / "preregistration.txt").write_text(
    f"sha256={PREREG_SHA}\nmode={MODE}\nmargin={chosen_margin}\neta_c4={chosen_eta_c4}\n"
    f"gamma={chosen_gamma}\nlgbm={best_lgbm_cfg}\naffected={affected}\n"
    f"source={source_domains}\nheld={held_domains}\n"
)
PRETEST_DONE = True
print(f"preregistration written {prereg_path} sha256={PREREG_SHA}")
print("Held-out scoring has not started.")
'''

C_TEST = r'''# Cell 4: held-out test (blocked until preregistration.json exists)
assert PRETEST_DONE and (OUT_DIR / "preregistration.json").is_file(), "preregistration must be written before test"
assert hashlib.sha256((OUT_DIR / "preregistration.json").read_bytes()).hexdigest() == PREREG_SHA
locked = json.loads((OUT_DIR / "preregistration.json").read_text())
assert locked["selected_on_source_val_only"]["margin"] == chosen_margin
print("prereg hash confirmed; starting held-out evaluation")
held_indices = {d: np.where(doms == d)[0] for d in held_domains}

CONTROLLERS = [
    ("C0", ETA0, chosen_margin, 1.0, None),
    ("C1", ETA0, chosen_margin, 1.0, None),
    ("C2", ETA0, chosen_margin, 1.0, None),
    ("C3", ETA0, chosen_margin, chosen_gamma, lgbm_final),
    ("C4", chosen_eta_c4, chosen_margin, 1.0, None),
]

test_rows = []
t0 = time.perf_counter()
for d in held_domains:
    ix = held_indices[d]
    for name, eta, marg, gam, mdl in CONTROLLERS:
        recs, _ = run_suite(ix, d, name, eta=eta, margin=marg, gamma=gam, lgbm=mdl)
        test_rows.extend(recs)
    print(f"  held {d} n={len(ix)}  ({time.perf_counter()-t0:.1f}s)")
curves = pd.DataFrame(test_rows)
curves.to_csv(OUT_DIR / "curves.csv", index=False)
print(f"wrote {OUT_DIR / 'curves.csv'} rows={len(curves)}  elapsed={time.perf_counter()-t0:.1f}s")
'''

C_VERDICT = r'''# Cell 5: metrics, paired bootstrap, pass rule, zip
def curve_pairs(df, a, b):
    """Matched-spend dq (a-b) per domain x scenario; nominal dq per domain x budget x scenario."""
    ms, nom = [], []
    for (dom, sc), g in df.groupby(["domain", "scenario"], sort=True):
        A = g[g.controller == a].sort_values("bf")
        B = g[g.controller == b].sort_values("bf")
        if len(A) < 2 or len(B) < 2:
            continue
        dq = common_interval_dq(A["mean_cost"].to_numpy(), A["mean_quality"].to_numpy(),
                                B["mean_cost"].to_numpy(), B["mean_quality"].to_numpy())
        if dq is not None:
            ms.append({"domain": dom, "scenario": sc, "dq_pp": dq})
        # pair budgets
        for bf in sorted(set(A.bf) & set(B.bf)):
            ra, rb = A[A.bf == bf].iloc[0], B[B.bf == bf].iloc[0]
            nom.append({"domain": dom, "scenario": sc, "bf": bf,
                        "dq_nom_pp": float(ra.mean_quality_pp - rb.mean_quality_pp),
                        "ratio_a": float(ra.budget_ratio), "ratio_b": float(rb.budget_ratio),
                        "ov100_a": int(ra.overrun_gt_100), "ov100_b": int(rb.overrun_gt_100),
                        "ov105_a": int(ra.overrun_gt_105), "ov105_b": int(rb.overrun_gt_105)})
    return pd.DataFrame(ms), pd.DataFrame(nom)

ms_c3c2, nom_c3c2 = curve_pairs(curves, "C3", "C2")
# primary: one number per domain (mean over scenarios)
dom_dq = ms_c3c2.groupby("domain")["dq_pp"].mean() if len(ms_c3c2) else pd.Series(dtype=float)
ci_dom = boot_ci(dom_dq.to_numpy(), N_BOOT, 20261130)
ci_ds = boot_ci(ms_c3c2["dq_pp"].to_numpy() if len(ms_c3c2) else np.array([]), N_BOOT, 20261131)

def rates(ctrl):
    g = curves[curves.controller == ctrl]
    return {
        "overrun_gt_100": float(g["overrun_gt_100"].mean()) if len(g) else None,
        "overrun_gt_105": float(g["overrun_gt_105"].mean()) if len(g) else None,
        "mean_spend_budget": float(g["budget_ratio"].mean()) if len(g) else None,
        "worst_spend_budget": float(g["budget_ratio"].max()) if len(g) else None,
        "mean_quality_pp": float(g["mean_quality_pp"].mean()) if len(g) else None,
        "n_cells": int(len(g)),
        "mean_refusal": float(g["refusal_rate"].mean()) if len(g) else None,
    }

rate_tbl = {c: rates(c) for c in ["C0", "C1", "C2", "C3", "C4"]}
# bootstrap overrun difference C3-C2 over cells (paired by domain, budget, scenario)
merged = nom_c3c2.copy() if len(nom_c3c2) else pd.DataFrame()
ci_ov100 = boot_ci((merged["ov100_a"] - merged["ov100_b"]).to_numpy() if len(merged) else np.array([]), N_BOOT, 20261132)
ci_ov105 = boot_ci((merged["ov105_a"] - merged["ov105_b"]).to_numpy() if len(merged) else np.array([]), N_BOOT, 20261133)
ci_ratio = boot_ci((merged["ratio_a"] - merged["ratio_b"]).to_numpy() if len(merged) else np.array([]), N_BOOT, 20261134)
ci_nomq = boot_ci(merged["dq_nom_pp"].to_numpy() if len(merged) else np.array([]), N_BOOT, 20261135)

dq_hat = ci_dom["mean"]
not_worse = (ci_dom["lo"] is not None) and (ci_dom["lo"] >= -NONINFERIOR_SLACK_PP)
improves = (dq_hat is not None) and (dq_hat >= QUALITY_MARGIN_PP)
ov_ok = (rate_tbl["C3"]["overrun_gt_100"] is not None
         and rate_tbl["C3"]["overrun_gt_100"] <= rate_tbl["C2"]["overrun_gt_100"] + 1e-15
         and rate_tbl["C3"]["overrun_gt_105"] <= rate_tbl["C2"]["overrun_gt_105"] + 1e-15)
promote = bool(not_worse and improves and ov_ok and ci_dom["n"] > 0)

# also report C0/C1/C4 vs C2 matched spend, not used for promotion
extra = {}
for a, b in (("C1", "C0"), ("C2", "C0"), ("C2", "C1"), ("C4", "C2"), ("C3", "C0")):
    ms, _ = curve_pairs(curves, a, b)
    dd = ms.groupby("domain")["dq_pp"].mean() if len(ms) else pd.Series(dtype=float)
    extra[f"{a}-vs-{b}"] = boot_ci(dd.to_numpy(), N_BOOT, 20261140 + zlib.crc32(f"{a}{b}".encode()) % 1000)

# per-scenario breakdown
per_sc = {}
for sc, g in (ms_c3c2.groupby("scenario") if len(ms_c3c2) else []):
    per_sc[sc] = boot_ci(g.groupby("domain")["dq_pp"].mean().to_numpy(), N_BOOT, 20261150 + zlib.crc32(str(sc).encode()) % 100)

verdict = {
    "mode": MODE,
    "promote_C3": promote,
    "reasons": {
        "matched_spend_dq_pp_C3_minus_C2": ci_dom,
        "not_significantly_worse": not_worse,
        "improves_by_margin_pp": QUALITY_MARGIN_PP,
        "point_estimate_meets_margin": improves,
        "overrun_no_higher": ov_ok,
        "overrun_gt_100_C3": rate_tbl["C3"]["overrun_gt_100"],
        "overrun_gt_100_C2": rate_tbl["C2"]["overrun_gt_100"],
        "overrun_gt_105_C3": rate_tbl["C3"]["overrun_gt_105"],
        "overrun_gt_105_C2": rate_tbl["C2"]["overrun_gt_105"],
    },
    "rates": rate_tbl,
    "ci_domain_x_scenario_ms": ci_ds,
    "ci_nominal_quality_pp": ci_nomq,
    "ci_overrun100_diff": ci_ov100,
    "ci_overrun105_diff": ci_ov105,
    "ci_spend_budget_diff": ci_ratio,
    "contrasts_matched_spend": extra,
    "per_scenario_ms_C3_C2": per_sc,
    "prereg_sha256": PREREG_SHA,
    "quotable": MODE == "MAIN",
}
(OUT_DIR / "verdict.json").write_text(json.dumps(verdict, indent=2, default=str))
(OUT_DIR / "rates.json").write_text(json.dumps(rate_tbl, indent=2))
if len(ms_c3c2):
    ms_c3c2.to_csv(OUT_DIR / "matched_spend_C3_minus_C2.csv", index=False)
if len(nom_c3c2):
    nom_c3c2.to_csv(OUT_DIR / "paired_cells_C3_C2.csv", index=False)
# compact summary table
sum_rows = []
for c, r in rate_tbl.items():
    sum_rows.append({"controller": c, **r})
pd.DataFrame(sum_rows).to_csv(OUT_DIR / "controller_summary.csv", index=False)

lines = []
flag = "PROMOTE C3" if promote else "DO NOT PROMOTE C3"
if MODE != "MAIN":
    flag = f"{flag}  [{MODE}: do not quote this verdict]"
lines.append(flag)
lines.append(f"MODE={MODE}  prereg={PREREG_SHA[:12]}  held={held_domains}  affected={affected}")
lines.append(f"settings: margin={chosen_margin}  eta_C4={chosen_eta_c4}  gamma={chosen_gamma}  lgbm={best_lgbm_cfg}")
def fmtci(ci):
    if ci["mean"] is None:
        return "NA"
    return f"{ci['mean']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}] n={ci['n']}"
lines.append(f"matched-spend dq C3-C2 (pp, domain units): {fmtci(ci_dom)}  margin required +{QUALITY_MARGIN_PP:.2f}")
lines.append(f"  not significantly worse (ci_lo >= {-NONINFERIOR_SLACK_PP}): {not_worse}; point meets margin: {improves}")
lines.append(f"overrun >100%  C3={rate_tbl['C3']['overrun_gt_100']}  C2={rate_tbl['C2']['overrun_gt_100']}  (no higher: {ov_ok})")
lines.append(f"overrun >105%  C3={rate_tbl['C3']['overrun_gt_105']}  C2={rate_tbl['C2']['overrun_gt_105']}")
lines.append("spend/budget and quality by controller:")
for c, r in rate_tbl.items():
    lines.append(f"  {c}: q_pp={r['mean_quality_pp']:.2f}  spend/b={r['mean_spend_budget']:.3f}  "
                 f"worst={r['worst_spend_budget']:.3f}  ov100={r['overrun_gt_100']:.3f}  ov105={r['overrun_gt_105']:.3f}  "
                 f"refuse={r['mean_refusal']:.3f}  cells={r['n_cells']}")
lines.append("Caveat: hard cap can still overshoot after an unseen 4x jump if the pre-call bound is too low.")
if MODE != "MAIN":
    lines.append(f"*** {MODE} smoke/quick run: do not quote this verdict as a result. ***")
text = "\n".join(lines) + "\n"
(OUT_DIR / "VERDICT.txt").write_text(text)
print(text)

# zip
zip_path = OUT_DIR.parent / f"lgbm_controller_results_{MODE}.zip"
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
        new_code_cell(C_FIT),
        new_code_cell(C_TEST),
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
