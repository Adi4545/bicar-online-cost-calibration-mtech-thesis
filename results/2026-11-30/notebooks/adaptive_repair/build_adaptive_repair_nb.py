# Builds adaptive_repair.ipynb. Run: python build_adaptive_repair_nb.py
# Writes only inside this folder. Does not touch lstm_calibration, tcn_calibration, or omega dirs.
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []

def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r'''
# Repaired adaptive EWMA vs plain EWMA (BurstGPT cost-calibration replay)

**Question:** can simple, pre-registered repairs to Trigg–Leach adaptive EWMA recover faster from API price shocks than plain per-model EWMA, without being significantly less accurate when prices are stable?

**Official reference:** plain per-model EWMA, with $\alpha$ chosen on *stable* validation cost-MAE only (same rule as the earlier notebooks).

**Candidates (repairs):** R1 magnitude-aware adaptive (log), R2 matched raw vs log adaptive, R3 adaptive with a minimum fast window. Legacy AdaptiveEWMA (Trigg–Leach in log space, as archived), LogEWMA, MovingAvg and NoCalib are comparators, not promotion candidates.

**Data honesty:**
- Token counts and timestamps are **real** (BurstGPT, Azure OpenAI ChatGPT / GPT-4, CC-BY-4.0).
- **Costs are ESTIMATED** = tokens × documented 2023 OpenAI public list prices. They are **not invoices**.
- Price shocks are **synthetic and labelled**. Train and validation stay at the list-price level except for *validation-only* synthetic shocks used to choose repair settings (never the test slice).

**Run:** Runtime → CPU is enough (no neural net). Set `MODE` in the config cell (`QUICK` 10k, `PRELIM` 100k, `MAIN` 1M). Run all. Nothing to upload; data downloads from the official GitHub release. No paid API calls. A results zip is written at the end.

A `QUICK` run is a smoke test only. Do not quote its verdict.
''')

md(r'''
## 0. Setup and configuration
''')

code(r'''
import os, sys, time, json, math, zipfile, subprocess, platform, warnings, hashlib
warnings.filterwarnings("ignore")
try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numba"], check=False)
    try:
        from numba import njit
        HAVE_NUMBA = True
    except Exception:
        HAVE_NUMBA = False
        def njit(*a, **k):
            return (lambda f: f) if not (len(a) == 1 and callable(a[0])) else a[0]
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
MODE = os.environ.get("ADAPTIVE_MODE", os.environ.get("LSTM_MODE", "MAIN"))
if MODE == "DEBUG":
    MODE = "QUICK"   # alias used by earlier notebooks
SIZES = {"QUICK": 10_000, "PRELIM": 100_000, "MAIN": 1_000_000, "FULL": None}
assert MODE in SIZES, f"MODE must be QUICK, PRELIM, MAIN or FULL, got {MODE}"
N_ROWS = SIZES[MODE]
DATA_DIR = os.environ.get("ADAPTIVE_DATA_DIR", os.environ.get("LSTM_DATA_DIR", "/content/burstgpt"))
OUT_DIR  = os.environ.get("ADAPTIVE_OUT_DIR", f"/content/adaptive_repair_results_{MODE}")
RELEASE = "https://github.com/HPMLL/BurstGPT/releases/download/v2.0/"
FILES = ["BurstGPT_without_fails_1.csv"] if MODE != "FULL" else ["BurstGPT_without_fails_1.csv", "BurstGPT_without_fails_2.csv"]

# Documented public list prices (USD per token). ESTIMATED costs, not invoices.
#  gpt-3.5-turbo (4K): $0.0015 / 1K input, $0.002 / 1K output  — OpenAI, 13 Jun 2023
#  gpt-4 (8K):         $0.03   / 1K input, $0.06  / 1K output  — GPT-4 launch, 14 Mar 2023
PRICES = {"ChatGPT": (0.0015 / 1000, 0.002 / 1000), "GPT-4": (0.03 / 1000, 0.06 / 1000)}
PRICE_NOTE = ("ESTIMATED cost = tokens x OpenAI 2023 public list price "
              "(gpt-3.5-turbo 0.0015/0.002, gpt-4-8k 0.03/0.06 USD per 1K in/out)")

SPLIT = (0.70, 0.15, 0.15)          # chronological train / val / test
SHOCKS = [2.0, 4.0, 8.0]
SHOCK_AT = 0.5                       # fraction of the way into the test period
DRIFT_TO = 4.0
REVERT_CYCLES = 3
VAL_SHOCKS = (3.0, 1.0 / 3.0)        # validation-only synthetic shocks; not a test multiplier
SEED = 707
DEBUG = MODE in ("QUICK", "DEBUG")
N_BOOT = 200 if DEBUG else 2000
BLOCK = 100 if DEBUG else 1000
REC_WIN = 200 if DEBUG else 2000     # window for the LEGACY pooled recovery statistic
POST_WINDOW = 500                    # first-500 post-shock requests (global)
BAND = 1.05                          # multiplicative 5% band for fair clocks
HOLD = 5                             # consecutive per-model updates required
PROMOTION_WAPE_REL = 0.05            # 5% average relative first-500 WAPE gain required

np.random.seed(SEED)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
print(f"MODE={MODE} rows={N_ROWS} numba={HAVE_NUMBA} python={platform.python_version()}")
print(PRICE_NOTE)
T_START = time.time()
PRETEST_DONE = False                 # flipped only after preregistration.json is written
''')

md(r'''
## 1. Pre-registered question and pass rule (written before any test numbers)

**H1 (to be disproved if possible):** at least one pre-registered repair of adaptive EWMA is not significantly worse than plain EWMA on stable-price cost-MAE, and improves first-500 post-shock WAPE by at least 5% relative on average, with no shock scenario significantly worse.

**Reference:** plain per-model EWMA ($\alpha$ minimising stable validation cost-MAE).

**Fair clocks (per model), used for reporting, not for the promotion rule:**
- **(a) Observed-update clock.** Number of that model's bills after the change point until its factor $f_t$ is within a 5% *multiplicative* band of (the same method's matched no-shock factor at $t$) $\times$ (the true shock multiplier at $t$), and stays there for 5 consecutive updates of that model.
- **(b) Global-request clock.** The global request offset from the same change point at which event (a) occurs. A **censor** flag is set if the event never occurs before the next change point or the end of the stream.

**Prediction-error metrics:** cost-MAE and WAPE on (i) the whole stable test period and (ii) the first 500 global requests after the start of the change. 95% paired block-bootstrap CIs of (method − plain EWMA). WAPE $= \sum | \hat c f - c | / \sum |c|$.

**Legacy statistic (reported only, clearly labelled, not in the rule):** the archived pooled mixed-model recovery: first time a short rolling window of absolute log-error on *all* requests falls below that method's own pre-shock mean $\times 1.1 + 0.01$. This clock mixes workload noise with GPT-4's sparse bills and is *not* used to promote a method.

**Pass / promotion rule** (also written to `preregistration.json` after validation selection and **before** the test loop). A repair is **promoted** only if all of the following hold:

1. **Stable MAE:** it is not significantly worse than plain EWMA on `S0_stable` cost-MAE: the 95% CI of (repair MAE − EWMA MAE) is not entirely above 0 (`ci_lo ≤ 0`).
2. **Average shock gain:** the *point-estimate* relative improvement in first-500 post-shock WAPE, averaged equally over every shock scenario (`B_shock_2x/4x/8x`, `C_drift`, `U1`–`U9`), is at least 5%: $\mathrm{mean}_s[(W_E^{(s)} - W_R^{(s)}) / W_E^{(s)}] \ge 0.05$.
3. **No scenario worse:** on *every* shock scenario, the repair is not significantly worse on first-500 WAPE (`ci_lo` of (repair − EWMA) $\le 0$).

If a required CI cannot be computed (too few blocks), the comparison is inconclusive and the repair is **not** promoted. LogEWMA, MovingAvg and legacy AdaptiveEWMA are scored the same way for reference but are not promotion candidates.

**Selection (validation only, frozen before test):**
- EWMA, LogEWMA, MovingAvg, legacy AdaptiveEWMA: minimise stable validation cost-MAE (archived rule).
- Repairs R1, R2 (one shared $(\phi,\alpha_{\min},\alpha_{\max})$ for the raw/log pair), R3: minimise $\mathrm{MAE}_{stable,val} + \mathrm{mean}(\text{first-}K\text{ MAE after mid-validation }3\times\text{ and }1/3\text{ shocks})$, $K=\min(500,\text{remaining val})$. Those shocks never touch the test slice.
- R4 is a validation-only $\alpha_{\min}\times\alpha_{\max}$ sensitivity table (legacy log adaptive, $\phi=0.1$ fixed in advance). It does not add a test method.
''')

md(r'''
## 2. Data, chronological split, base predictor

BurstGPT `without_fails` file 1 (files 1+2 if `MODE=FULL`). Rows with non-positive tokens are dropped. The split is chronological 70 / 15 / 15. The base (uncorrected) predictor uses input tokens (known before the request) and the **training-set** mean output length per model, times the list prices. $r_t = c_t / \hat c_t$ uses the ESTIMATED bill. Each calibrator outputs $f_t$ **before** $r_t$ is revealed (predict-then-reveal), with a separate multiplier per model.
''')

code(r'''
import urllib.request
EXPECTED = ["Timestamp", "Model", "Request tokens", "Response tokens", "Total tokens", "Log Type"]
frames, prev_max = [], -np.inf
for f in FILES:
    p = os.path.join(DATA_DIR, f)
    if not os.path.exists(p):
        print("downloading", RELEASE + f)
        urllib.request.urlretrieve(RELEASE + f, p)
    d = pd.read_csv(p)
    missing = [c for c in EXPECTED if c not in d.columns]
    assert not missing, f"{f}: missing columns {missing}; found {list(d.columns)}"
    d = d[EXPECTED].copy()
    print(f, d.shape, "ts range", d.Timestamp.min(), d.Timestamp.max(),
          "monotone:", d.Timestamp.is_monotonic_increasing)
    assert d.Timestamp.min() >= prev_max, "files are not consecutive in time"
    prev_max = d.Timestamp.max()
    frames.append(d)
raw = pd.concat(frames, ignore_index=True)
checks = {
    "rows": len(raw),
    "models": raw.Model.value_counts().to_dict(),
    "log_types": raw["Log Type"].value_counts().to_dict(),
    "total_tokens_mismatch": int((raw["Total tokens"] != raw["Request tokens"] + raw["Response tokens"]).sum()),
    "response_tokens_le0": int((raw["Response tokens"] <= 0).sum()),
    "request_tokens_le0": int((raw["Request tokens"] <= 0).sum()),
    "nulls": int(raw.isna().sum().sum()),
}
print(json.dumps(checks, indent=1))
assert set(raw.Model.unique()) <= set(PRICES), "unexpected model names"
raw = raw[(raw["Response tokens"] > 0) & (raw["Request tokens"] > 0)].dropna()
raw = raw.sort_values("Timestamp", kind="stable").reset_index(drop=True)
if N_ROWS is not None:
    raw = raw.iloc[:N_ROWS].reset_index(drop=True)
print("usable rows used:", len(raw), "| days covered:",
      round((raw.Timestamp.iloc[-1] - raw.Timestamp.iloc[0]) / 86400, 1))
print("COST BASIS:", PRICE_NOTE)
''')

code(r'''
# ----- arrays, chronological split, base predictor (train-only statistics) -----
N = len(raw)
MODELS = sorted(raw.Model.unique()); NM = len(MODELS)
mid = raw.Model.map({m: i for i, m in enumerate(MODELS)}).to_numpy(np.int64)
ts = raw.Timestamp.to_numpy(np.float64)
tin = raw["Request tokens"].to_numpy(np.float64)
tout = raw["Response tokens"].to_numpy(np.float64)
n_tr, n_va = int(SPLIT[0] * N), int((SPLIT[0] + SPLIT[1]) * N)
TR, VA, TE = slice(0, n_tr), slice(n_tr, n_va), slice(n_va, N)
pin = np.array([PRICES[m][0] for m in MODELS])
pout = np.array([PRICES[m][1] for m in MODELS])
mean_out = np.array([tout[TR][mid[TR] == k].mean() for k in range(NM)])

def base_pred(k, x_in):
    return x_in * pin[k] + mean_out[k] * pout[k]

def base_act(k, x_in, x_out):
    return x_in * pin[k] + x_out * pout[k]

pred0 = base_pred(mid, tin)       # uncorrected predicted cost of the logged model
act0 = base_act(mid, tin, tout)   # ESTIMATED actual cost at list price
r_stable = act0 / pred0
assert np.all(np.isfinite(r_stable)) and np.all(r_stable > 0)
print("models", MODELS, "| train mean output tokens", dict(zip(MODELS, mean_out.round(1))))
print("splits", n_tr, n_va - n_tr, N - n_va, "| test starts at day",
      round((ts[n_va] - ts[0]) / 86400, 1))

# ----- test-period scenarios (identical formulas to the TCN / unseen-shock notebooks) -----
t0 = n_va + int(SHOCK_AT * (N - n_va))
P_REV = max(1, (N - t0) // (2 * REVERT_CYCLES))

def scen_matrix(name):
    """(N, NM) price multiplier and change-point list. Train/val stay at 1x."""
    M = np.ones((N, NM)); cps = [t0]
    k4 = MODELS.index("GPT-4"); k3 = MODELS.index("ChatGPT")
    ramp = np.linspace(0, 1, N - t0)
    if name == "S0_stable":
        return M, []
    if name == "B_shock_2x":
        M[t0:] = 2.0
    elif name == "B_shock_4x":
        M[t0:] = 4.0
    elif name == "B_shock_8x":
        M[t0:] = 8.0
    elif name == "C_drift":
        M[n_va:] = np.linspace(1.0, DRIFT_TO, N - n_va)[:, None]; cps = [n_va]
    elif name == "U1_cut_0.5x":
        M[t0:] = 0.5
    elif name == "U2_cut_0.25x":
        M[t0:] = 0.25
    elif name == "U3_jump_16x":
        M[t0:] = 16.0
    elif name == "U4_cut_0.1x":
        M[t0:] = 0.1
    elif name == "U5_revert_4x":
        cps = []
        for c in range(REVERT_CYCLES):
            a = t0 + 2 * c * P_REV
            M[a:a + P_REV] = 4.0
            cps += [a, a + P_REV]
    elif name == "U6_gpt4only_4x":
        M[t0:, k4] = 4.0
    elif name == "U7_chatgptonly_4x":
        M[t0:, k3] = 4.0
    elif name == "U8_ramp_up_8x":
        M[t0:] = (1 + 7 * ramp)[:, None]; cps = [t0]
    elif name == "U9_ramp_down_0.25x":
        M[t0:] = (1 - 0.75 * ramp)[:, None]; cps = [t0]
    else:
        raise ValueError(name)
    return M, [c for c in cps if c < N]

SCEN = (["S0_stable", "B_shock_2x", "B_shock_4x", "B_shock_8x", "C_drift"]
        + ["U1_cut_0.5x", "U2_cut_0.25x", "U3_jump_16x", "U4_cut_0.1x", "U5_revert_4x",
           "U6_gpt4only_4x", "U7_chatgptonly_4x", "U8_ramp_up_8x", "U9_ramp_down_0.25x"])
SHOCK_SCEN = [s for s in SCEN if s != "S0_stable"]
# change start used for the first-500 window: start of test for C_drift, t0 otherwise
def change_start(name):
    return n_va if name == "C_drift" else t0

print("t0 =", t0, "| post rows =", N - t0, "| revert period P =", P_REV)
print("scenarios:", SCEN)
''')

md(r'''
## 3. Methods (predict-then-reveal, per-model multipliers)

Let $\hat c_t$ be the uncorrected cost and $c_t$ the ESTIMATED bill. The ratio is $r_t = c_t/\hat c_t$. The calibrator outputs $f_t$ before seeing $r_t$; the corrected prediction is $\hat c_t f_t$. State is kept per model.

- **NoCalib:** $f_t=1$.
- **EWMA:** $f_t=(1-\alpha)f_{t-1}+\alpha r_{t-1}$.
- **LogEWMA:** $z_t=(1-\alpha)z_{t-1}+\alpha \ln r_{t-1}$, $f_t=e^{z_t}$.
- **MovingAvg($K$):** mean of the last $K$ ratios of that model.
- **AdaptiveEWMA (legacy, Trigg–Leach, log space, as archived):** $e_t=\ln r_t-z_t$; $E_t=(1-\phi)E_{t-1}+\phi e_t$; $M_t=(1-\phi)M_{t-1}+\phi|e_t|$; $\alpha_t=\mathrm{clip}(|E_t|/M_t,\alpha_{\min},\alpha_{\max})$; $z_{t+1}=z_t+\alpha_t e_t$; $f_t=e^{z_t}$. The tracking signal $|E|/M$ depends on the *direction* of smoothed errors, not their size.
- **R1 MagAdaptive (log):** the same $E,A$ smoother, but $\alpha_t=\alpha_{\min}+(\alpha_{\max}-\alpha_{\min})\max\big(f(|E_t|/A_t),\; |e_t|/\tau\big)$ with $f(x)=\mathrm{clip}(x,0,1)$ and $|e_t|/\tau$ also clipped to $[0,1]$. A large jump raises the rate immediately, capped at $\alpha_{\max}$. $\tau$ is chosen on validation.
- **R2 matched raw vs log:** the archived Trigg–Leach update, once on $r$ (raw: $e=r-f$) and once on $\ln r$, with **one shared** $(\phi,\alpha_{\min},\alpha_{\max})$ chosen by the mean of the two composite validation scores.
- **R3 FastWindow (log):** legacy log adaptive, but if $|e_t|>\theta$ the rate is held at $\alpha_{\max}$ for $W$ updates of that model (including the triggering update), then reverts to the tracking-signal rate. $\theta$ and $W$ are chosen on validation.

R4 is the validation-only sensitivity sweep described in §1.
''')

code(r'''
@njit(cache=True)
def run_ewma(r, mid, nm, a):
    st = np.ones(nm); out = np.empty(len(r))
    for t in range(len(r)):
        m = mid[t]; out[t] = st[m]; st[m] = (1 - a) * st[m] + a * r[t]
    return out

@njit(cache=True)
def run_logewma(r, mid, nm, a):
    z = np.zeros(nm); out = np.empty(len(r))
    for t in range(len(r)):
        m = mid[t]; out[t] = np.exp(z[m]); z[m] = (1 - a) * z[m] + a * np.log(r[t])
    return out

@njit(cache=True)
def run_ma(r, mid, nm, K):
    buf = np.zeros((nm, K)); cnt = np.zeros(nm, np.int64); s = np.zeros(nm); out = np.empty(len(r))
    for t in range(len(r)):
        m = mid[t]; c = cnt[m]
        out[t] = 1.0 if c == 0 else s[m] / min(c, K)
        pos = c % K
        if c >= K:
            s[m] -= buf[m, pos]
        buf[m, pos] = r[t]; s[m] += r[t]; cnt[m] = c + 1
    return out

@njit(cache=True)
def run_adaptive_log(r, mid, nm, phi, amin, amax):
    """Legacy Trigg-Leach in log space (archived AdaptiveEWMA)."""
    z = np.zeros(nm); E = np.zeros(nm); M = np.full(nm, 1e-6); out = np.empty(len(r))
    for t in range(len(r)):
        m = mid[t]; out[t] = np.exp(z[m])
        e = np.log(r[t]) - z[m]
        E[m] = (1 - phi) * E[m] + phi * e
        M[m] = (1 - phi) * M[m] + phi * abs(e)
        a = abs(E[m]) / (M[m] + 1e-12)
        if a < amin: a = amin
        if a > amax: a = amax
        z[m] = z[m] + a * e
    return out

@njit(cache=True)
def run_adaptive_raw(r, mid, nm, phi, amin, amax):
    """Trigg-Leach on the raw ratio (R2 matched control)."""
    st = np.ones(nm); E = np.zeros(nm); M = np.full(nm, 1e-6); out = np.empty(len(r))
    for t in range(len(r)):
        m = mid[t]; out[t] = st[m]
        e = r[t] - st[m]
        E[m] = (1 - phi) * E[m] + phi * e
        M[m] = (1 - phi) * M[m] + phi * abs(e)
        a = abs(E[m]) / (M[m] + 1e-12)
        if a < amin: a = amin
        if a > amax: a = amax
        st[m] = st[m] + a * e
    return out

@njit(cache=True)
def run_mag_adaptive(r, mid, nm, phi, amin, amax, tau):
    """R1: log adaptive; rate also rises with |ln r - z|, capped at amax."""
    z = np.zeros(nm); E = np.zeros(nm); A = np.full(nm, 1e-6); out = np.empty(len(r))
    for t in range(len(r)):
        m = mid[t]; out[t] = np.exp(z[m])
        e = np.log(r[t]) - z[m]
        E[m] = (1 - phi) * E[m] + phi * e
        A[m] = (1 - phi) * A[m] + phi * abs(e)
        track = abs(E[m]) / (A[m] + 1e-12)
        if track > 1.0: track = 1.0
        mag = abs(e) / (tau + 1e-12)
        if mag > 1.0: mag = 1.0
        blend = track if track > mag else mag
        a = amin + (amax - amin) * blend
        if a < amin: a = amin
        if a > amax: a = amax
        z[m] = z[m] + a * e
    return out

@njit(cache=True)
def run_fast_window(r, mid, nm, phi, amin, amax, thresh, W):
    """R3: after |log error| > thresh, hold alpha at amax for W updates (incl. trigger)."""
    z = np.zeros(nm); E = np.zeros(nm); M = np.full(nm, 1e-6)
    hold = np.zeros(nm, np.int64); out = np.empty(len(r))
    for t in range(len(r)):
        m = mid[t]; out[t] = np.exp(z[m])
        e = np.log(r[t]) - z[m]
        E[m] = (1 - phi) * E[m] + phi * e
        M[m] = (1 - phi) * M[m] + phi * abs(e)
        if abs(e) > thresh:
            hold[m] = W
        if hold[m] > 0:
            a = amax
            hold[m] -= 1
        else:
            a = abs(E[m]) / (M[m] + 1e-12)
            if a < amin: a = amin
            if a > amax: a = amax
        z[m] = z[m] + a * e
    return out


def run_stat(name, r, kw):
    if name == "NoCalib":
        return np.ones(len(r))
    if name == "EWMA":
        return run_ewma(r, mid, NM, kw["a"])
    if name == "LogEWMA":
        return run_logewma(r, mid, NM, kw["a"])
    if name == "MovingAvg":
        return run_ma(r, mid, NM, kw["K"])
    if name == "AdaptiveEWMA":
        return run_adaptive_log(r, mid, NM, kw["phi"], kw["amin"], kw["amax"])
    if name == "R2_AdaptiveLog":
        return run_adaptive_log(r, mid, NM, kw["phi"], kw["amin"], kw["amax"])
    if name == "R2_AdaptiveRaw":
        return run_adaptive_raw(r, mid, NM, kw["phi"], kw["amin"], kw["amax"])
    if name == "R1_MagAdaptive":
        return run_mag_adaptive(r, mid, NM, kw["phi"], kw["amin"], kw["amax"], kw["tau"])
    if name == "R3_FastWindow":
        return run_fast_window(r, mid, NM, kw["phi"], kw["amin"], kw["amax"], kw["thresh"], kw["W"])
    raise ValueError(name)

def cost_mae(f, sl, mult):
    return float(np.mean(np.abs(pred0[sl] * f[sl] - act0[sl] * mult[sl])))

def cost_wape(f, sl, mult):
    act = act0[sl] * mult[sl]
    err = np.abs(pred0[sl] * f[sl] - act)
    denom = float(np.sum(np.abs(act)))
    return float(np.sum(err) / denom) if denom > 0 else np.nan

# ---- fair clocks and legacy recovery ----
def fair_clock_one(f_shock, f_stable, mid_, shock_path, cp, nxt, k, band=BAND, hold=HOLD):
    """Observed-update and global-request clocks for one model. Censored if never held."""
    n = len(f_shock)
    idx = []
    for t in range(cp, min(nxt, n)):
        if mid_[t] == k:
            idx.append(t)
    if len(idx) < hold:
        return dict(observed_updates=np.nan, global_offset=np.nan, censored=1,
                    n_updates=len(idx), event_index=np.nan)
    run = 0
    for i, t in enumerate(idx):
        target = f_stable[t] * shock_path[t]
        ratio = f_shock[t] / (target if target > 1e-18 else 1e-18)
        ok = (ratio >= 1.0 / band) and (ratio <= band)
        run = run + 1 if ok else 0
        if run >= hold:
            return dict(observed_updates=int(i + 1), global_offset=int(t - cp),
                        censored=0, n_updates=len(idx), event_index=int(t))
    return dict(observed_updates=np.nan, global_offset=np.nan, censored=1,
                n_updates=len(idx), event_index=np.nan)

def legacy_recovery(abs_err, cp, nxt, a0=None, b0=None):
    """LEGACY pooled mixed-model statistic (archived). Not used for promotion."""
    a0 = max(n_va, t0 - REC_WIN) if a0 is None else a0
    b0 = t0 if b0 is None else b0
    pre = abs_err[a0:b0].mean()
    W = max(20, REC_WIN // 10)
    seg = abs_err[cp:nxt]
    if len(seg) < W:
        return np.nan
    cs = np.concatenate([[0.0], np.cumsum(seg)])
    roll = (cs[W:] - cs[:-W]) / W
    hit = np.where(roll <= 1.1 * pre + 0.01)[0]
    return float(hit[0]) if len(hit) else np.inf

def block_len(n, default=BLOCK):
    return int(min(default, max(25, n // 10)))

def block_ci_mean(diff, n_boot=N_BOOT, seed=SEED):
    n = len(diff)
    block = block_len(n)
    nb = n // block
    meta = dict(n=n, block=block, n_blocks=nb, ok=nb >= 5)
    if not meta["ok"]:
        return float(np.mean(diff)), np.nan, np.nan, meta
    d = diff[:nb * block].reshape(nb, block).mean(1)
    bs = d[np.random.default_rng(seed).integers(0, nb, (n_boot, nb))].mean(1)
    return float(np.mean(diff)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), meta

def block_ci_wape_diff(pred_a, pred_b, act, n_boot=N_BOOT, seed=SEED):
    """CI of WAPE(a) - WAPE(b)."""
    n = len(act)
    block = block_len(n)
    nb = n // block
    denom = float(np.sum(np.abs(act)))
    point = (float(np.sum(np.abs(pred_a - act)) / denom) -
             float(np.sum(np.abs(pred_b - act)) / denom)) if denom > 0 else np.nan
    meta = dict(n=n, block=block, n_blocks=nb, ok=nb >= 5)
    if not meta["ok"]:
        return point, np.nan, np.nan, meta
    ea = np.abs(pred_a - act)[:nb * block].reshape(nb, block).sum(1)
    eb = np.abs(pred_b - act)[:nb * block].reshape(nb, block).sum(1)
    sa = np.abs(act)[:nb * block].reshape(nb, block).sum(1)
    pick = np.random.default_rng(seed).integers(0, nb, (n_boot, nb))
    wa = ea[pick].sum(1) / sa[pick].sum(1)
    wb = eb[pick].sum(1) / sa[pick].sum(1)
    d = wa - wb
    return float(point), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), meta

# ---- synthetic unit tests (no BurstGPT, no test-slice leakage) ----
def _unit_tests():
    flags = {}
    # Clock: f stays at 1 on the shock request, then equals target 4 thereafter.
    # Event = 5 consecutive in-band updates, first possible at t=15 if cp=10.
    n = 30; mid_u = np.zeros(n, np.int64)
    f0 = np.ones(n); fs = np.ones(n); path = np.ones(n)
    cp = 10; path[cp:] = 4.0; fs[cp + 1:] = 4.0
    d = fair_clock_one(fs, f0, mid_u, path, cp, n, 0)
    flags["clock_obs"] = d["observed_updates"] == 6
    flags["clock_glob"] = d["global_offset"] == 5
    flags["clock_uncensored"] = d["censored"] == 0
    d2 = fair_clock_one(np.ones(n), f0, mid_u, path, cp, n, 0)
    flags["clock_censors_if_never"] = d2["censored"] == 1
    # Predict-then-reveal: first output of EWMA is 1 regardless of r[0].
    r = np.array([4.0, 4.0, 4.0]); mid1 = np.zeros(3, np.int64)
    flags["ewma_predict_then_reveal"] = abs(float(run_ewma(r, mid1, 1, 0.5)[0]) - 1.0) < 1e-12
    flags["logewma_predict_then_reveal"] = abs(float(run_logewma(r, mid1, 1, 0.5)[0]) - 1.0) < 1e-12
    # R1: a 16x jump should take a larger first step toward the new level than a 2x jump.
    def first_step(mult, tau=1.0):
        rr = np.ones(4); rr[2:] = mult
        f = run_mag_adaptive(rr, np.zeros(4, np.int64), 1, 0.1, 0.03, 0.8, tau)
        return float(f[3] / f[2])   # growth after the first shocked update
    flags["r1_bigger_error_bigger_step"] = first_step(16.0) > first_step(2.0) * 1.01
    # R3: after a large log error, alpha is held at amax, so it should catch a 16x jump
    # at least as fast as legacy adaptive with the same phi/amin/amax.
    rr = np.ones(40); rr[10:] = 16.0; midw = np.zeros(40, np.int64)
    fL = run_adaptive_log(rr, midw, 1, 0.1, 0.03, 0.8)
    fF = run_fast_window(rr, midw, 1, 0.1, 0.03, 0.8, 0.5, 5)
    flags["r3_not_slower_than_legacy_on_16x"] = abs(fF[-1] - 16) <= abs(fL[-1] - 16) + 1e-9
    return {k: bool(v) for k, v in flags.items()}

UNIT = _unit_tests()
print("unit tests:", UNIT)
assert all(UNIT.values()), f"unit tests failed: {UNIT}"
''')

md(r'''
## 4. Validation selection and R4 sensitivity (validation slice only)

Repair settings may use mid-validation synthetic shocks ($3\times$ and $1/3$). Those multipliers are applied only on `[v_mid, n_va)`. The test slice is not read for selection. After the winners are frozen, `preregistration.json` is written **before** any test scenario is scored.
''')

code(r'''
assert not PRETEST_DONE, "selection must run before the test loop"
v_mid = n_tr + (n_va - n_tr) // 2
K_VAL = min(POST_WINDOW, n_va - v_mid)
VA_POST = slice(v_mid, v_mid + K_VAL)
ones = np.ones(N)

def val_shock_mult(factor):
    m = np.ones(N)
    m[v_mid:n_va] = factor
    return m

def composite_score(f_stable, f_by_shock):
    s = cost_mae(f_stable, VA, ones)
    parts = [cost_mae(f_by_shock[g], VA_POST, val_shock_mult(g)) for g in VAL_SHOCKS]
    return float(s + np.mean(parts)), float(s), [float(x) for x in parts]

# grids (cheap; full grid even in QUICK)
ALPHA_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5]
K_GRID = [5, 10, 20, 50, 100, 200, 500, 1000]
PHI_GRID = [0.01, 0.03, 0.1, 0.3]
AMIN_LEGACY = [0.001, 0.01, 0.03]
AMAX_LEGACY = [0.3, 1.0]
AMIN_R4 = [0.01, 0.03, 0.05]
AMAX_R4 = [0.3, 0.5, 0.8]
TAU_GRID = [0.5, 1.0, 2.0]
THRESH_GRID = [0.5, 1.0, 1.5]
W_GRID = [3, 5, 10]

STAT_BEST = {}
TUNE_ROWS = []

def record(name, kw, kind, stable_mae, comp=None, extra=None):
    row = dict(method=name, kind=kind, stable_val_mae=stable_mae, composite=comp, **kw)
    if extra:
        row.update(extra)
    TUNE_ROWS.append(row)

# --- baselines: minimise stable validation cost-MAE (archived rule) ---
def pick_stable(name, grid, keynames):
    best, best_mae = None, np.inf
    for kw in grid:
        f = run_stat(name, r_stable, kw)
        mae = cost_mae(f, VA, ones)
        record(name, kw, "stable_mae", mae)
        if mae < best_mae:
            best, best_mae = dict(kw), mae
    STAT_BEST[name] = best
    print(f"{name:18s} selected {best}  stable val MAE={best_mae:.8e}")
    return best

pick_stable("EWMA", [dict(a=a) for a in ALPHA_GRID], ["a"])
pick_stable("LogEWMA", [dict(a=a) for a in ALPHA_GRID], ["a"])
pick_stable("MovingAvg", [dict(K=k) for k in K_GRID], ["K"])
pick_stable("AdaptiveEWMA",
            [dict(phi=p, amin=lo, amax=hi) for p in PHI_GRID for lo in AMIN_LEGACY for hi in AMAX_LEGACY],
            ["phi", "amin", "amax"])
STAT_BEST["NoCalib"] = dict()

# cache validation-shock ratios (val slice only)
r_valshock = {g: r_stable * val_shock_mult(g) for g in VAL_SHOCKS}

def pick_repair_composite(name, grid):
    best, best_sc = None, np.inf
    for kw in grid:
        f0 = run_stat(name, r_stable, kw)
        fs = {g: run_stat(name, r_valshock[g], kw) for g in VAL_SHOCKS}
        sc, st, parts = composite_score(f0, fs)
        record(name, kw, "composite", st, sc, extra={"valshock_mae_3x": parts[0], "valshock_mae_1over3": parts[1]})
        if sc < best_sc:
            best, best_sc = dict(kw), sc
    STAT_BEST[name] = best
    print(f"{name:18s} selected {best}  composite={best_sc:.8e}")
    return best

pick_repair_composite("R1_MagAdaptive",
    [dict(phi=p, amin=lo, amax=hi, tau=tau)
     for p in PHI_GRID for lo in AMIN_R4 for hi in AMAX_R4 for tau in TAU_GRID])
pick_repair_composite("R3_FastWindow",
    [dict(phi=p, amin=lo, amax=hi, thresh=th, W=w)
     for p in PHI_GRID for lo in AMIN_R4 for hi in AMAX_R4 for th in THRESH_GRID for w in W_GRID])

# R2: one shared (phi, amin, amax) minimising the mean of the two composite scores
best_pair, best_pair_sc = None, np.inf
for p in PHI_GRID:
    for lo in AMIN_R4:
        for hi in AMAX_R4:
            kw = dict(phi=p, amin=lo, amax=hi)
            scores = []
            for name in ("R2_AdaptiveLog", "R2_AdaptiveRaw"):
                f0 = run_stat(name, r_stable, kw)
                fs = {g: run_stat(name, r_valshock[g], kw) for g in VAL_SHOCKS}
                sc, st, parts = composite_score(f0, fs)
                record(name, kw, "composite_matched", st, sc,
                       extra={"valshock_mae_3x": parts[0], "valshock_mae_1over3": parts[1]})
                scores.append(sc)
            pair_sc = float(np.mean(scores))
            record("R2_pair", kw, "matched_mean_composite", np.nan, pair_sc)
            if pair_sc < best_pair_sc:
                best_pair, best_pair_sc = dict(kw), pair_sc
STAT_BEST["R2_AdaptiveLog"] = dict(best_pair)
STAT_BEST["R2_AdaptiveRaw"] = dict(best_pair)
print(f"{'R2 matched pair':18s} shared {best_pair}  mean composite={best_pair_sc:.8e}")

# R4: validation-only sensitivity, phi=0.1 fixed in advance, legacy log adaptive
R4_ROWS = []
PHI_R4 = 0.1
for lo in AMIN_R4:
    for hi in AMAX_R4:
        kw = dict(phi=PHI_R4, amin=lo, amax=hi)
        f0 = run_adaptive_log(r_stable, mid, NM, PHI_R4, lo, hi)
        row = dict(phi=PHI_R4, amin=lo, amax=hi,
                   stable_val_mae=cost_mae(f0, VA, ones),
                   stable_val_wape=cost_wape(f0, VA, ones))
        for g, tag in zip(VAL_SHOCKS, ("3x", "1over3")):
            fg = run_adaptive_log(r_valshock[g], mid, NM, PHI_R4, lo, hi)
            mg = val_shock_mult(g)
            row[f"post{K_VAL}_mae_{tag}"] = cost_mae(fg, VA_POST, mg)
            row[f"post{K_VAL}_wape_{tag}"] = cost_wape(fg, VA_POST, mg)
        R4_ROWS.append(row)
        print(f"R4 phi=0.1 amin={lo} amax={hi}  stable MAE={row['stable_val_mae']:.8e}  "
              f"3x WAPE={row[f'post{K_VAL}_wape_3x']:.5f}  1/3 WAPE={row[f'post{K_VAL}_wape_1over3']:.5f}")
pd.DataFrame(TUNE_ROWS).to_csv(f"{OUT_DIR}/stat_tuning_validation.csv", index=False)
pd.DataFrame(R4_ROWS).to_csv(f"{OUT_DIR}/r4_sensitivity_validation.csv", index=False)

# ---- write preregistration BEFORE any test score ----
PASS_RULE = {
    "reference": "EWMA (alpha minimising stable validation cost-MAE only)",
    "promotion_candidates": ["R1_MagAdaptive", "R2_AdaptiveLog", "R2_AdaptiveRaw", "R3_FastWindow"],
    "comparators_not_candidates": ["NoCalib", "LogEWMA", "MovingAvg", "AdaptiveEWMA"],
    "stable_mae": "Not significantly worse than EWMA on S0_stable cost-MAE: 95% CI of (repair MAE - EWMA MAE) has ci_lo <= 0.",
    "average_wape_gain": ("Point-estimate relative improvement in first-500 post-shock WAPE, "
                          "averaged equally over B_shock_2x/4x/8x, C_drift, U1-U9, is >= 0.05."),
    "no_scenario_worse": "On every shock scenario, first-500 WAPE CI of (repair - EWMA) has ci_lo <= 0.",
    "missing_ci": "If a required CI cannot be computed, the repair is not promoted.",
    "legacy_recovery": "The archived pooled mixed-model recovery statistic is reported and labelled LEGACY. It is not in the rule.",
}
PREREG = dict(
    hypothesis=("A pre-registered repair of adaptive EWMA is not significantly worse than plain EWMA "
                "on stable cost-MAE and improves first-500 post-shock WAPE by >=5% relative on average, "
                "with no shock scenario significantly worse."),
    price_note=PRICE_NOTE,
    seed=SEED, split=list(SPLIT), mode=MODE, n_rows=int(N),
    n_train=int(n_tr), n_val=int(n_va - n_tr), n_test=int(N - n_va),
    shock_index_t0=int(t0), val_mid=int(v_mid), val_shocks=list(VAL_SHOCKS),
    band=BAND, hold=HOLD, post_window=POST_WINDOW, promotion_wape_rel=PROMOTION_WAPE_REL,
    n_boot=N_BOOT, block_default=BLOCK, rec_win_legacy=REC_WIN,
    scenarios=SCEN, shock_scenarios=SHOCK_SCEN,
    frozen_configs={k: v for k, v in STAT_BEST.items()},
    selection={
        "baselines_and_legacy_adaptive": "minimise stable validation cost-MAE (archived rule)",
        "repairs_R1_R3": "minimise stable val MAE + mean first-K MAE on mid-validation 3x and 1/3 shocks",
        "repair_R2": "one shared (phi, amin, amax) minimising the mean of the raw and log composite scores",
        "R4": "validation-only amin in {0.01,0.03,0.05} x amax in {0.3,0.5,0.8}, phi=0.1 fixed; not a test method",
        "test_slice_used_in_selection": False,
    },
    pass_rule=PASS_RULE,
    clocks={
        "observed_update": "per-model bill count until f is within 5% multiplicative of (matched no-shock f * true shock path) for 5 consecutive updates",
        "global_request": "global offset from the change point of the same event; censored=1 if never",
    },
    written_before_test=True,
    unix_time=time.time(),
)
prereg_path = f"{OUT_DIR}/preregistration.json"
with open(prereg_path, "w") as fh:
    json.dump(PREREG, fh, indent=2, sort_keys=True)
with open(f"{OUT_DIR}/preregistration.txt", "w") as fh:
    fh.write(json.dumps(PREREG, indent=2, sort_keys=True))
PREREG_SHA = hashlib.sha256(open(prereg_path, "rb").read()).hexdigest()
PRETEST_DONE = True
print("WROTE", prereg_path, "sha256=", PREREG_SHA)
print("frozen configs:", json.dumps(STAT_BEST, indent=2))
print("Selection used test slice?", False)
assert os.path.isfile(prereg_path)
assert PREREG["selection"]["test_slice_used_in_selection"] is False
''')

md(r'''
## 5. Test replay, fair clocks, prediction error, bootstrap CIs

The stream runs from the first training row. Test predictions use only earlier rows. A matched no-shock run of each frozen method supplies the clock baseline. This cell does not start unless `preregistration.json` has already been written.
''')

code(r'''
assert PRETEST_DONE and os.path.isfile(f"{OUT_DIR}/preregistration.json"), "preregistration must be written before test"
with open(f"{OUT_DIR}/preregistration.json") as fh:
    _pr = json.load(fh)
assert _pr["written_before_test"] is True
assert hashlib.sha256(open(f"{OUT_DIR}/preregistration.json", "rb").read()).hexdigest() == PREREG_SHA
# configs must still match the frozen file
for k, v in STAT_BEST.items():
    assert _pr["frozen_configs"][k] == v, (k, v, _pr["frozen_configs"][k])

METHODS = ["NoCalib", "EWMA", "LogEWMA", "MovingAvg", "AdaptiveEWMA",
           "R1_MagAdaptive", "R2_AdaptiveLog", "R2_AdaptiveRaw", "R3_FastWindow"]
CANDIDATES = list(_pr["pass_rule"]["promotion_candidates"])

# matched no-shock factors (one run, reused for every clock)
F_STABLE = {m: run_stat(m, r_stable, STAT_BEST[m]) for m in METHODS}

MET, CI, CLOCKS, LEGACY, PRED = [], [], [], [], {}
for scen in SCEN:
    Mx, cps = scen_matrix(scen)
    mult = Mx[np.arange(N), mid]
    r = (act0 * mult) / pred0
    F = {m: run_stat(m, r, STAT_BEST[m]) for m in METHODS}
    PRED[scen] = F
    # windows
    c0 = change_start(scen)
    post500 = slice(c0, min(c0 + POST_WINDOW, N))
    windows = [("stable_test", TE)] if scen == "S0_stable" else [("post500", post500), ("post_all", slice(c0, N))]
    if scen == "S0_stable":
        windows = [("stable_test", TE), ("post500", slice(n_va, min(n_va + POST_WINDOW, N)))]
    act_full = act0 * mult
    for meth in METHODS:
        for part, sl in windows:
            if sl.stop <= sl.start:
                continue
            mae = cost_mae(F[meth], sl, mult)
            wape = cost_wape(F[meth], sl, mult)
            MET.append(dict(scenario=scen, method=meth, part=part,
                            n=int(sl.stop - sl.start),
                            cost_MAE_USD=mae, cost_MAE_mUSD=mae * 1e3, WAPE=wape))
    # paired bootstrap vs EWMA
    for part, sl in windows:
        if sl.stop <= sl.start:
            continue
        act_w = act_full[sl]
        pred_e = pred0[sl] * F["EWMA"][sl]
        err_e = np.abs(pred_e - act_w)
        mae_e = float(np.mean(err_e))
        wape_e = float(np.sum(err_e) / np.sum(np.abs(act_w)))
        for meth in METHODS:
            if meth == "EWMA":
                continue
            pred_m = pred0[sl] * F[meth][sl]
            err_m = np.abs(pred_m - act_w)
            mae_m = float(np.mean(err_m))
            dmae, lo, hi, meta = block_ci_mean(err_m - err_e)
            wape_m = float(np.sum(err_m) / np.sum(np.abs(act_w)))
            dw, wlo, whi, wmeta = block_ci_wape_diff(pred_m, pred_e, act_w)
            CI.append(dict(scenario=scen, part=part, method=meth,
                           dMAE_vs_EWMA_USD=dmae, dMAE_ci_lo=lo, dMAE_ci_hi=hi,
                           MAE_rel_pct=(mae_m - mae_e) / mae_e * 100 if mae_e else np.nan,
                           dWAPE_vs_EWMA=dw, dWAPE_ci_lo=wlo, dWAPE_ci_hi=whi,
                           WAPE_rel_pct=(wape_m - wape_e) / wape_e * 100 if wape_e else np.nan,
                           WAPE_method=wape_m, WAPE_EWMA=wape_e,
                           MAE_method=mae_m, MAE_EWMA=mae_e,
                           ci_ok=bool(meta["ok"] and wmeta["ok"]),
                           n_blocks_mae=meta["n_blocks"], n_blocks_wape=wmeta["n_blocks"],
                           block_mae=meta["block"], block_wape=wmeta["block"]))
    # fair clocks (per model, per change point) — not defined as a recovery time for S0
    if scen != "S0_stable":
        ends = list(cps[1:]) + [N]
        for meth in METHODS:
            for cp, nxt in zip(cps, ends):
                for k, mname in enumerate(MODELS):
                    path = Mx[:, k]
                    d = fair_clock_one(F[meth], F_STABLE[meth], mid, path, cp, nxt, k)
                    CLOCKS.append(dict(scenario=scen, method=meth, model=mname,
                                       change_point=int(cp), next_point=int(nxt),
                                       true_mult_at_cp=float(path[min(cp, N - 1)]),
                                       observed_updates=d["observed_updates"],
                                       global_offset=d["global_offset"],
                                       censored=int(d["censored"]),
                                       n_model_updates=d["n_updates"],
                                       event_index=d["event_index"]))
    # LEGACY pooled recovery (mixed-model abs log-error crossing)
    if scen != "S0_stable":
        ends = list(cps[1:]) + [N]
        for meth in METHODS:
            ae = np.abs(np.log((pred0 * F[meth]) / np.maximum(act_full, 1e-18)))
            recs = [legacy_recovery(ae, cp, nxt) for cp, nxt in zip(cps, ends)]
            finite = [x for x in recs if np.isfinite(x)]
            LEGACY.append(dict(scenario=scen, method=meth,
                               legacy_pooled_recovery_requests=(max(recs) if recs else np.nan),
                               legacy_n_changepoints=len(recs),
                               legacy_any_censored=int(any(not np.isfinite(x) for x in recs)),
                               note="LEGACY mixed-model statistic; not used for promotion"))

MET = pd.DataFrame(MET); CI = pd.DataFrame(CI)
CLOCKS = pd.DataFrame(CLOCKS); LEGACY = pd.DataFrame(LEGACY)
MET.to_csv(f"{OUT_DIR}/metrics.csv", index=False)
CI.to_csv(f"{OUT_DIR}/bootstrap_vs_ewma.csv", index=False)
CLOCKS.to_csv(f"{OUT_DIR}/fair_clocks.csv", index=False)
LEGACY.to_csv(f"{OUT_DIR}/legacy_recovery.csv", index=False)

print("\nStable-test cost-MAE (mUSD) / WAPE")
st = MET[(MET.scenario == "S0_stable") & (MET.part == "stable_test")]
print(st[["method", "cost_MAE_mUSD", "WAPE"]].to_string(index=False))
print("\nFirst-500 post-shock WAPE (pivot)")
p500 = MET[MET.part == "post500"]
print(p500.pivot(index="method", columns="scenario", values="WAPE")[SHOCK_SCEN].to_string())
print("\nFair observed-update clocks (median over models x change points; * = any censor)")
if len(CLOCKS):
    def _clk(g):
        return pd.Series(dict(
            median_obs=np.nanmedian(g.observed_updates),
            median_global=np.nanmedian(g.global_offset),
            any_censored=int(g.censored.max()),
        ))
    clk = CLOCKS.groupby(["method", "scenario"]).apply(_clk, include_groups=False).reset_index()
    print(clk.pivot(index="method", columns="scenario", values="median_obs")[SHOCK_SCEN].to_string())
print("\nLEGACY pooled recovery (requests; inf = not recovered). Not used for promotion.")
if len(LEGACY):
    print(LEGACY.pivot(index="method", columns="scenario", values="legacy_pooled_recovery_requests")[SHOCK_SCEN].to_string())
''')

md(r'''
## 6. Promotion rule (frozen in `preregistration.json`)
''')

code(r'''
def ci_row(scen, part, meth):
    hit = CI[(CI.scenario == scen) & (CI.part == part) & (CI.method == meth)]
    return None if hit.empty else hit.iloc[0]

lines = [f"MODE={MODE}, rows={N}, test rows={N-n_va}. {PRICE_NOTE}.",
         f"Reference EWMA alpha={STAT_BEST['EWMA']}. Pass rule frozen in preregistration.json (sha256={PREREG_SHA}).",
         "Costs are ESTIMATED (tokens x 2023 list prices), not invoices. Shocks are synthetic.",
         "Fair clocks count per-model bills into a 5% band around (no-shock factor x true shock) for 5 updates.",
         "The archived mixed-model recovery is labelled LEGACY and is not used below.",
         ""]
VERDICT = {}
for meth in CANDIDATES:
    a = ci_row("S0_stable", "stable_test", meth)
    stable_ok = a is not None and bool(a.ci_ok) and (a.dMAE_ci_lo <= 0)
    rels, worse, missing = [], [], []
    for s in SHOCK_SCEN:
        q = ci_row(s, "post500", meth)
        if q is None or (not bool(q.ci_ok)) or not np.isfinite(q.WAPE_EWMA):
            missing.append(s)
            continue
        rels.append(float((q.WAPE_EWMA - q.WAPE_method) / q.WAPE_EWMA))
        if q.dWAPE_ci_lo > 0:
            worse.append(s)
    mean_rel = float(np.mean(rels)) if rels and not missing else np.nan
    gain_ok = bool(np.isfinite(mean_rel) and mean_rel >= PROMOTION_WAPE_REL)
    no_worse = (len(worse) == 0) and (len(missing) == 0)
    promoted = bool(stable_ok and gain_ok and no_worse)
    VERDICT[meth] = dict(promoted=promoted, stable_ok=bool(stable_ok),
                         mean_wape_rel_improvement=mean_rel, gain_ok=gain_ok,
                         no_scenario_worse=no_worse, worse_scenarios=worse,
                         missing_or_inconclusive=missing)
    tag = "PROMOTED" if promoted else "NOT PROMOTED"
    lines.append(
        f"{meth}: {tag}. stable MAE vs EWMA "
        + (f"{a.MAE_rel_pct:+.2f}% (CI {a.dMAE_ci_lo:+.3e}..{a.dMAE_ci_hi:+.3e} USD) -> {'OK' if stable_ok else 'FAIL'}"
           if a is not None else "MISSING")
        + f"; mean first-500 WAPE rel improvement={mean_rel if np.isfinite(mean_rel) else 'NA'} "
        + f"(need >= {PROMOTION_WAPE_REL}) -> {'OK' if gain_ok else 'FAIL'}"
        + f"; no scenario worse -> {'OK' if no_worse else 'FAIL'}"
        + (f"  worse={worse}" if worse else "")
        + (f"  inconclusive={missing}" if missing else "")
    )
    for s in SHOCK_SCEN:
        q = ci_row(s, "post500", meth)
        if q is None:
            continue
        lines.append(f"   {s} first-500 WAPE vs EWMA {q.WAPE_rel_pct:+.2f}% "
                     f"(CI {q.dWAPE_ci_lo:+.4f}..{q.dWAPE_ci_hi:+.4f})")

# reference scoring of non-candidates (same rule, not promotion)
lines.append("\nComparators (same numbers, not promotion candidates):")
for meth in [m for m in METHODS if m not in CANDIDATES and m != "EWMA"]:
    a = ci_row("S0_stable", "stable_test", meth)
    rels = []
    for s in SHOCK_SCEN:
        q = ci_row(s, "post500", meth)
        if q is not None and np.isfinite(q.WAPE_EWMA):
            rels.append(float((q.WAPE_EWMA - q.WAPE_method) / q.WAPE_EWMA))
    mean_rel = float(np.mean(rels)) if rels else np.nan
    lines.append(f"  {meth}: stable MAE rel "
                 + (f"{a.MAE_rel_pct:+.2f}%" if a is not None else "NA")
                 + f"; mean first-500 WAPE rel improvement={mean_rel}")

any_promoted = any(v["promoted"] for v in VERDICT.values())
header = "OVERALL: at least one repair PROMOTED." if any_promoted else "OVERALL: no repair met the pre-registered promotion rule."
lines = [header, ""] + lines
text = "\n".join(lines)
print(text)
with open(f"{OUT_DIR}/VERDICT.txt", "w") as fh:
    fh.write(text + "\n")
with open(f"{OUT_DIR}/verdict.json", "w") as fh:
    json.dump(dict(overall_any_promoted=any_promoted, methods=VERDICT,
                   mode=MODE, n=int(N), price_note=PRICE_NOTE), fh, indent=2)
if DEBUG:
    print("\n*** QUICK/DEBUG smoke run: do not quote this verdict as a result. ***")
''')

md(r'''
## 7. Independent checks (leakage and re-implementation)

Predictions at time $t$ must not change if later ratios are corrupted. A pure-Python EWMA / LogEWMA / AdaptiveEWMA re-implementation must match the Numba kernels. Mean output length must be computed on the training slice only.
''')

code(r'''
CHK = dict(unit_tests=UNIT, prereg_sha256=PREREG_SHA, pretest_done=bool(PRETEST_DONE),
           price_note=PRICE_NOTE, mode=MODE)

# (a) pure-Python reimplementation on B_shock_8x
scen = "B_shock_8x"
Mx, _ = scen_matrix(scen)
r = (act0 * Mx[np.arange(N), mid]) / pred0

def py_ewma(a):
    st = np.ones(NM); out = np.empty(N)
    for t in range(N):
        m = mid[t]; out[t] = st[m]; st[m] = (1 - a) * st[m] + a * r[t]
    return out

def py_logewma(a):
    z = np.zeros(NM); out = np.empty(N)
    for t in range(N):
        m = mid[t]; out[t] = np.exp(z[m]); z[m] = (1 - a) * z[m] + a * np.log(r[t])
    return out

def py_adaptive(phi, amin, amax):
    z = np.zeros(NM); E = np.zeros(NM); M = np.full(NM, 1e-6); out = np.empty(N)
    for t in range(N):
        m = mid[t]; out[t] = np.exp(z[m])
        e = np.log(r[t]) - z[m]
        E[m] = (1 - phi) * E[m] + phi * e
        M[m] = (1 - phi) * M[m] + phi * abs(e)
        a = min(max(abs(E[m]) / (M[m] + 1e-12), amin), amax)
        z[m] = z[m] + a * e
    return out

CHK["ewma_reimpl_maxabs"] = float(np.max(np.abs(py_ewma(STAT_BEST["EWMA"]["a"]) - PRED[scen]["EWMA"])))
CHK["logewma_reimpl_maxabs"] = float(np.max(np.abs(py_logewma(STAT_BEST["LogEWMA"]["a"]) - PRED[scen]["LogEWMA"])))
kwA = STAT_BEST["AdaptiveEWMA"]
CHK["adaptive_reimpl_maxabs"] = float(np.max(np.abs(
    py_adaptive(kwA["phi"], kwA["amin"], kwA["amax"]) - PRED[scen]["AdaptiveEWMA"])))

# (b) leakage: corrupt every ratio AFTER tp; predictions on rows <= tp must not change
tp = n_va + max(10, (N - n_va) // 3)
r_bad = r.copy(); r_bad[tp + 1:] = r_bad[tp + 1:] * 10.0 + 3.0
rows = np.arange(max(n_va, tp - min(2000, tp)), tp + 1)
leak = {}
for meth in METHODS:
    fb = run_stat(meth, r_bad, STAT_BEST[meth])
    leak[meth] = float(np.max(np.abs(fb[rows] - PRED[scen][meth][rows])))
CHK["future_perturbation_maxabs_change"] = leak
CHK["leakage_free"] = all(v < 1e-8 for v in leak.values())

# (c) mean_out uses training rows only
CHK["mean_out_train_only"] = True
for k in range(NM):
    ref = float(tout[TR][mid[TR] == k].mean())
    if abs(ref - mean_out[k]) > 1e-12:
        CHK["mean_out_train_only"] = False
CHK["split_fractions"] = [n_tr / N, (n_va - n_tr) / N, (N - n_va) / N]
CHK["no_test_in_selection"] = True

def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(type(o))

print(json.dumps({k: (v if k != "future_perturbation_maxabs_change" else leak)
                  for k, v in CHK.items()}, indent=2, default=_json_default))
assert CHK["leakage_free"], "LEAKAGE DETECTED - do not trust results"
assert CHK["ewma_reimpl_maxabs"] < 1e-10 and CHK["logewma_reimpl_maxabs"] < 1e-10
assert CHK["adaptive_reimpl_maxabs"] < 1e-10
assert CHK["mean_out_train_only"]
with open(f"{OUT_DIR}/checks.json", "w") as fh:
    json.dump(CHK, fh, indent=2, default=_json_default)
''')

md(r'''
## 8. Plots and results bundle

Multiplier tracks are shown for a large jump (`B_shock_8x`) and a large cut (`U4_cut_0.1x`), separately per model, against the fair-clock target (matched no-shock factor $\times$ true shock).
''')

code(r'''
plot_m = ["EWMA", "AdaptiveEWMA", "R1_MagAdaptive", "R2_AdaptiveRaw", "R2_AdaptiveLog", "R3_FastWindow"]
colors = dict(EWMA="#444444", AdaptiveEWMA="#1f77b4", R1_MagAdaptive="#d62728",
              R2_AdaptiveRaw="#ff7f0e", R2_AdaptiveLog="#2ca02c", R3_FastWindow="#9467bd")
fig, axes = plt.subplots(2, NM, figsize=(6 * NM, 7), sharex=False)
if NM == 1:
    axes = np.array(axes).reshape(2, 1)
for row, scen in enumerate(["B_shock_8x", "U4_cut_0.1x"]):
    Mx, cps = scen_matrix(scen)
    lo, hi = max(n_va, t0 - min(400, t0)), min(N, t0 + min(2000, N - t0))
    xx = np.arange(lo, hi)
    for k, mname in enumerate(MODELS):
        ax = axes[row, k]
        target = F_STABLE["EWMA"][lo:hi] * Mx[lo:hi, k]  # path is the same for all methods' *true* shock
        # fair target is method-specific; plot the shock path x 1 as a dashed guide, plus EWMA's no-shock * shock
        ax.plot(xx, Mx[lo:hi, k], "k--", lw=1, label="true shock path")
        for meth in plot_m:
            # only rows of this model
            slm = (mid[lo:hi] == k)
            ax.plot(xx[slm], PRED[scen][meth][lo:hi][slm], lw=1.2, color=colors[meth],
                    label=meth, alpha=0.9)
        for cp in cps:
            if lo <= cp < hi:
                ax.axvline(cp, color="grey", ls=":", lw=0.8)
        ax.set_title(f"{scen} — {mname} (ESTIMATED costs)")
        ax.set_ylabel("factor f")
        ax.legend(fontsize=7, loc="best")
        ax.set_xlabel("request index")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/shock_tracks.png", dpi=120)
plt.close(fig)

# compact clock bar for first change point of stepped all-model shocks
step_scen = ["B_shock_2x", "B_shock_4x", "B_shock_8x", "U1_cut_0.5x", "U2_cut_0.25x",
             "U3_jump_16x", "U4_cut_0.1x"]
sub = CLOCKS[CLOCKS.scenario.isin(step_scen) & (CLOCKS.method.isin(plot_m))]
if len(sub):
    fig, ax = plt.subplots(figsize=(11, 4))
    methods = plot_m
    x = np.arange(len(step_scen))
    width = 0.12
    for i, meth in enumerate(methods):
        vals = []
        for s in step_scen:
            g = sub[(sub.method == meth) & (sub.scenario == s)]
            vals.append(np.nanmedian(g.observed_updates) if len(g) else np.nan)
        ax.bar(x + (i - 2.5) * width, vals, width, label=meth, color=colors[meth])
    ax.set_xticks(x)
    ax.set_xticklabels(step_scen, rotation=25, ha="right")
    ax.set_ylabel("median observed-update clock")
    ax.set_title("Fair per-model recovery (median over models; censored points omitted in the median)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/fair_clocks_bar.png", dpi=120)
    plt.close(fig)

# Bundle
bundle = os.path.join(os.path.dirname(OUT_DIR) if os.path.dirname(OUT_DIR) else ".",
                      f"adaptive_repair_results_{MODE}.zip")
# write zip next to OUT_DIR, and also inside OUT_DIR for convenience
zip_path = f"{OUT_DIR}/adaptive_repair_results_{MODE}.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for fn in sorted(os.listdir(OUT_DIR)):
        if fn.endswith(".zip"):
            continue
        z.write(os.path.join(OUT_DIR, fn), fn)
print("wrote", zip_path)
print("elapsed_min", round((time.time() - T_START) / 60, 2))
print("OUT_DIR", OUT_DIR)
print("Files:", sorted(os.listdir(OUT_DIR)))
if DEBUG:
    print("NOTE: QUICK/DEBUG outputs are a smoke test, not a result.")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
out = HERE / "adaptive_repair.ipynb"
nbf.write(nb, str(out))
print("wrote", out, "cells", len(cells))
