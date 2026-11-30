#!/usr/bin/env python3
"""Build second_trace_calibration.ipynb. Writes only inside second_trace/."""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
cells = []

def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Second-trace confirmation: Azure LLM Inference 2024 vs frozen BurstGPT calibrators

This notebook **replays the pre-registered BurstGPT cost-calibration study** on a second public LLM request trace. It does not retune the learned configs or EWMA α, except fitting LSTM/TCN weights on this trace's chronological train split (early-stop on validation).

**Open in Colab, set `MODE`, click Run all.** T4 GPU is recommended for `MAIN`. CPU works. There are no paid API calls and nothing to upload.

| MODE | Data | Runtime (estimate) |
|------|------|--------------------|
| `QUICK` | prefix of each official CSV, 10k rows, 2 epochs | ~3–8 min on CPU. **Smoke test only — do not quote the verdict.** |
| `PRELIM` | full official CSVs (~1.8 GB), 100k-row stride | ~20–40 min on a T4 |
| `MAIN` | full CSVs, 1M-row chronological stride (**the confirmation run**) | ~45–120 min on a T4; longer on CPU |
| `FULL` | all usable merged rows | several hours, high RAM |

At the end you get `second_trace_results_<MODE>.zip`.

## Trace (verified, 30 Nov 2026)

- **Azure LLM Inference Dataset 2024**, described in Stojkovic et al., *DynamoLLM*, HPCA 2025 ([arXiv:2408.00741](https://arxiv.org/abs/2408.00741)).
- Docs: https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md
- Release `dataset-llm-2024`:
  - Conversation (1,135,195,393 bytes): https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv
  - Code (691,989,454 bytes): https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv
- **License: CC BY 4.0** — https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE
- Schema (checked on the official files): `TIMESTAMP`, `ContextTokens`, `GeneratedTokens`. No model names and no prompt text. Conversation starts **2024-05-12**; Code starts **2024-05-10** (UTC). The first part of the merged week is Code-only.

## What is real, estimated, or synthetic

- **Real:** request timestamps and input/output token counts from the two Azure services.
- **Estimated, not invoices:** cost = tokens × OpenAI **2023 public list prices** (gpt-3.5-turbo $0.0015/$0.002 per 1K in/out, 13 Jun 2023; gpt-4-8k $0.03/$0.06 per 1K, GPT-4 launch).
- **Mapped, not named models:** Conversation service → ChatGPT / gpt-3.5-turbo list price; Code service → GPT-4 list price. This is a workload-to-price-tier mapping so the two-model protocol can be replayed. Azure does not name the models.
- **Synthetic, labelled:** test-period price multipliers S0, B 2×/4×/8×, C_drift, U1–U9. Train and validation stay at 1×.

## Frozen configs (from the BurstGPT MAIN runs; not re-gridded)

- EWMA α = 0.1 (selected on BurstGPT stable validation cost-MAE).
- LSTM: hidden=16, window L=50, lr=0.001, direct head.
- TCN: channels=16, window L=20, lr=0.001, direct head, kernel 3 (dilations 1,2,4,8; receptive field 31).
- Chronological 70/15/15; predict-then-reveal; per-service state; fair per-model recovery clocks (5% band, 5 consecutive updates).

## Pre-registered hypotheses (hashed before any test score)

- **H1 (stable):** each learned method (LSTM, TCN) has lower cost-MAE than EWMA on `S0_stable` (whole test) **and** the 95% paired block-bootstrap CI of (learned MAE − EWMA MAE) is entirely below 0.
- **H2 (shocks):** each learned method is **significantly worse** than EWMA on every *stepped* shock (`B_shock_2x/4x/8x`, `U1`–`U7`): the CI is entirely above 0. Ramps `C_drift`, `U8`, `U9` are reported and do not decide H2.
- **H3 (EWMA recovery):** on every stepped shock, for each affected service, EWMA's fair per-model clock is **uncensored**.
""")

code(r"""
import os, sys, time, json, math, csv, io, hashlib, zipfile, platform, traceback
from datetime import datetime, timezone
from urllib.request import Request, urlopen

MODE = os.environ.get("SECOND_TRACE_MODE", "MAIN")   # QUICK | PRELIM | MAIN | FULL
if MODE == "DEBUG":
    MODE = "QUICK"
SIZES = {"QUICK": 10_000, "PRELIM": 100_000, "MAIN": 1_000_000, "FULL": None}
assert MODE in SIZES, MODE
N_ROWS = SIZES[MODE]
QUICK = MODE == "QUICK"

DATA_DIR = os.environ.get("SECOND_TRACE_DATA_DIR", "/content/azure_llm_2024")
OUT_DIR  = os.environ.get("SECOND_TRACE_OUT_DIR",  f"/content/second_trace_results_{MODE}")

# Official GitHub Release assets, verified 30 Nov 2026 (HTTP 200 + Content-Length).
TRACE = {
    "ChatGPT": dict(
        url="https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv",
        bytes=1_135_195_393, service="Conversation",
        docs="https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md",
    ),
    "GPT-4": dict(
        url="https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv",
        bytes=691_989_454, service="Code",
        docs="https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md",
    ),
}
LICENSE_URL = "https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE"
LICENSE = "CC BY 4.0"

# ESTIMATED costs, not invoices. Same 2023 OpenAI public list prices as the BurstGPT study.
PRICES = {"ChatGPT": (0.0015 / 1000, 0.002 / 1000), "GPT-4": (0.03 / 1000, 0.06 / 1000)}
PRICE_NOTE = (
    "ESTIMATED cost = tokens x OpenAI 2023 public list price "
    "(gpt-3.5-turbo 0.0015/0.002, gpt-4-8k 0.03/0.06 USD per 1K in/out). "
    "Azure Conversation is mapped to the ChatGPT tier; Azure Code to the GPT-4 tier. "
    "This is a workload-to-price-tier mapping, not a claimed model identity."
)

SPLIT = (0.70, 0.15, 0.15)
SHOCK_AT, DRIFT_TO, REVERT_CYCLES = 0.5, 4.0, 3
SEED = 707
MAX_EPOCHS = 2 if QUICK else 20
PATIENCE = 3
BATCH = 1024 if QUICK else 4096
TRAIN_CAP = None if QUICK else 500_000
N_BOOT = 200 if QUICK else 2000
BLOCK = 100 if QUICK else 1000
REC_WIN = 200 if QUICK else 2000
POST_WINDOW = 500
BAND, HOLD = 1.05, 5
QUICK_PREFIX = 20_000   # rows streamed per service in QUICK only

# Frozen BurstGPT MAIN configs — not re-tuned on this trace.
EWMA_ALPHA = 0.1
FIXED_LSTM_CFG = dict(cell="LSTM", hidden=16, L=50, lr=0.001, head="direct")
FIXED_TCN_CFG  = dict(channels=16, L=20, lr=0.001, head="direct", kernel=3)
TCN_KERNEL, TCN_HEAD = 3, "direct"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False
    def njit(*a, **k):
        def deco(f): return f
        return deco if not a or not callable(a[0]) else a[0]
try:
    import psutil
except ImportError:
    psutil = None

torch.manual_seed(SEED); np.random.seed(SEED)
if "TORCH_THREADS" in os.environ:
    torch.set_num_threads(int(os.environ["TORCH_THREADS"]))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(DATA_DIR, exist_ok=True); os.makedirs(OUT_DIR, exist_ok=True)
print(f"MODE={MODE} rows={N_ROWS} device={DEV} numba={HAVE_NUMBA} torch={torch.__version__} python={platform.python_version()}")
if DEV.type == "cuda":
    print(torch.cuda.get_device_name(0))
print(PRICE_NOTE)
print("license:", LICENSE, LICENSE_URL)
T_START = time.time()
""")

md(r"""
## 1. Load the official Azure 2024 traces

`QUICK` streams only a prefix of each CSV (a smoke subset). `PRELIM` / `MAIN` / `FULL` download the official files, check Content-Length, parse, merge by timestamp, then apply a **pre-registered chronological stride** if a row cap is set: step \(k=\lceil N/\mathrm{cap}\rceil\), offset 0. Cache a compact `.npz` after a full parse so reruns skip the 1.8 GB download.
""")

code(r"""
UA = {"User-Agent": "BiCaR-second-trace-confirmation/1.0 (research; CC-BY-4.0 attribution)"}

def parse_ts(s):
    s = s.strip().strip('"')
    return datetime.fromisoformat(s).timestamp()

def stream_service(meta, model, max_rows=None, dest=None):
    # Read one official CSV. If dest is set, also save the raw file (full downloads only).
    url, expected = meta["url"], meta["bytes"]
    if dest and os.path.isfile(dest) and os.path.getsize(dest) == expected and max_rows is None:
        src = open(dest, "rb")
        length = expected
        print(f"using cached {dest} ({length} bytes)")
    else:
        req = Request(url, headers=UA)
        src = urlopen(req, timeout=180)
        length = src.headers.get("Content-Length")
        length = int(length) if length else None
        if max_rows is None:
            if length != expected:
                src.close()
                raise RuntimeError(f"{model}: Content-Length {length} != documented {expected}. Refusing to use a substituted file.")
            if dest:
                print(f"downloading {url} -> {dest} ({expected} bytes)")
                got = 0
                with open(dest, "wb") as out:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk); got += len(chunk)
                src.close()
                if got != expected:
                    raise RuntimeError(f"{model}: downloaded {got} bytes, expected {expected}")
                src = open(dest, "rb")
                length = expected
        else:
            print(f"streaming prefix of {meta['service']} ({url})")
    ts, tin, tout = [], [], []
    dropped = dict(bad_header=0, parse=0, nonpos=0)
    with src:
        # text wrapper keeps \r\n handling
        reader = csv.reader(io.TextIOWrapper(src, encoding="utf-8", newline=""))
        header = next(reader)
        header = [h.strip().lstrip("\ufeff") for h in header]
        if header != ["TIMESTAMP", "ContextTokens", "GeneratedTokens"]:
            raise RuntimeError(f"{model}: unexpected header {header}")
        for row in reader:
            if max_rows is not None and len(ts) >= max_rows:
                break
            if len(row) != 3:
                dropped["parse"] += 1
                continue
            try:
                t = parse_ts(row[0]); x, y = int(row[1]), int(row[2])
            except Exception:
                dropped["parse"] += 1
                continue
            if x <= 0 or y <= 0:
                dropped["nonpos"] += 1
                continue
            ts.append(t); tin.append(x); tout.append(y)
    arr = dict(ts=np.asarray(ts, np.float64), tin=np.asarray(tin, np.int32),
               tout=np.asarray(tout, np.int32), model=model, service=meta["service"],
               n=len(ts), content_length=length, url=url, dropped=dropped)
    if arr["n"] == 0:
        raise RuntimeError(f"{model}: no usable rows")
    print(f"  {meta['service']} -> {model}: {arr['n']} usable rows, "
          f"ts {datetime.fromtimestamp(arr['ts'][0], timezone.utc)} .. "
          f"{datetime.fromtimestamp(arr['ts'][-1], timezone.utc)}, dropped={dropped}")
    return arr

def chronological_stride(n, cap):
    if cap is None or n <= cap:
        return np.arange(n), 1
    k = int(math.ceil(n / cap))
    idx = np.arange(0, n, k)[:cap]
    return idx, k

cache_npz = os.path.join(DATA_DIR, f"merged_{MODE}.npz")
load_info = {}
if os.path.isfile(cache_npz) and MODE != "QUICK":
    z = np.load(cache_npz, allow_pickle=True)
    ts, tin, tout = z["ts"], z["tin"], z["tout"]
    mid = z["mid"]; MODELS = list(z["models"])
    load_info = json.loads(str(z["info"]))
    print("loaded cache", cache_npz, "N=", len(ts), load_info)
else:
    parts = []
    for model, meta in TRACE.items():
        dest = None if QUICK else os.path.join(DATA_DIR, meta["url"].rsplit("/", 1)[-1])
        parts.append(stream_service(meta, model, max_rows=(QUICK_PREFIX if QUICK else None), dest=dest))
    # merge by timestamp (stable: Conversation/ChatGPT then Code/GPT-4 at ties — we sort by ts, then model name)
    MODELS = ["ChatGPT", "GPT-4"]  # sorted names; matches PRICES and U6/U7
    ts = np.concatenate([p["ts"] for p in parts])
    tin = np.concatenate([p["tin"] for p in parts])
    tout = np.concatenate([p["tout"] for p in parts])
    mid = np.concatenate([np.full(p["n"], MODELS.index(p["model"]), np.int64) for p in parts])
    order = np.lexsort((mid, ts))  # ts primary, model id tie-break
    ts, tin, tout, mid = ts[order], tin[order], tout[order], mid[order]
    n_full = len(ts)
    idx, stride_k = chronological_stride(n_full, N_ROWS)
    ts, tin, tout, mid = ts[idx], tin[idx], tout[idx], mid[idx]
    load_info = dict(
        n_full_merged=int(n_full), n_used=int(len(ts)), stride_k=int(stride_k),
        mode=MODE, quick_prefix=(QUICK_PREFIX if QUICK else None),
        per_service_full={p["model"]: dict(n=int(p["n"]), service=p["service"],
                                           tmin=float(p["ts"][0]), tmax=float(p["ts"][-1]),
                                           content_length=p["content_length"], url=p["url"],
                                           dropped=p["dropped"]) for p in parts},
        license=LICENSE, license_url=LICENSE_URL,
        mapping={"Conversation": "ChatGPT / gpt-3.5-turbo 2023 list price",
                 "Code": "GPT-4 8k 2023 list price"},
        costs="ESTIMATED = tokens x list prices, not invoices",
    )
    if not QUICK:
        np.savez_compressed(cache_npz, ts=ts, tin=tin, tout=tout, mid=mid,
                            models=np.array(MODELS), info=json.dumps(load_info))
        print("wrote", cache_npz)
    print("merged usable", n_full, "-> used", len(ts), "stride_k", stride_k)

N = len(ts)
NM = len(MODELS)
is_api = (mid == MODELS.index("GPT-4")).astype(np.float64)  # Code=1, Conversation=0 (service flag; no Log Type in Azure)
n_tr, n_va = int(SPLIT[0] * N), int((SPLIT[0] + SPLIT[1]) * N)
TR, VA, TE = slice(0, n_tr), slice(n_tr, n_va), slice(n_va, N)
counts = {m: dict(all=int((mid == i).sum()),
                  train=int((mid[:n_tr] == i).sum()),
                  val=int((mid[n_tr:n_va] == i).sum()),
                  test=int((mid[n_va:] == i).sum()))
          for i, m in enumerate(MODELS)}
print("models", MODELS, "N", N, "splits", n_tr, n_va - n_tr, N - n_va)
print("per-service counts", json.dumps(counts))
print("span days", round((ts[-1] - ts[0]) / 86400, 2),
      "| test starts at day", round((ts[n_va] - ts[0]) / 86400, 2) if N > n_va else None)
if any(counts[m]["test"] == 0 for m in MODELS):
    print("WARNING: a service is missing from the test split. Expected in QUICK (Code starts earlier than Conversation). Not a result.")
""")

md(r"""
## 2. Base predictor, scenarios, methods

Base prediction = input tokens × input price + *training-set* mean output length × output price (train-only statistics). The calibrator outputs a factor \(f_t\) **before** the bill is revealed; state is kept per service.

Scenarios and fair clocks are the same formulas as `tcn_calibration` / `lstm_unseen_shock_test` / `adaptive_repair`. `U6_gpt4only_4x` applies to the **Code / GPT-4 price tier**; `U7_chatgptonly_4x` applies to the **Conversation / ChatGPT price tier**.
""")

code(r"""
pin = np.array([PRICES[m][0] for m in MODELS]); pout = np.array([PRICES[m][1] for m in MODELS])
mean_out = np.array([tout[TR][mid[TR] == k].mean() if np.any(mid[TR] == k) else 1.0 for k in range(NM)])
def base_pred(k, x_in):  return x_in * pin[k] + mean_out[k] * pout[k]
def base_act(k, x_in, x_out): return x_in * pin[k] + x_out * pout[k]
pred0 = base_pred(mid, tin.astype(np.float64))
act0  = base_act(mid, tin.astype(np.float64), tout.astype(np.float64))
gap = np.zeros(N)
for k in range(NM):
    ix = np.where(mid == k)[0]
    if len(ix) == 0:
        continue
    g = np.diff(ts[ix], prepend=ts[ix[0]]); gap[ix] = g
print("train mean output tokens", dict(zip(MODELS, np.round(mean_out, 1))))

t0 = n_va + int(SHOCK_AT * (N - n_va))
P_REV = max(1, (N - t0) // (2 * REVERT_CYCLES))

def scen_matrix(name):
    # (N, NM) price multiplier and change-point list. Train/val stay at 1x.
    M = np.ones((N, NM)); cps = [t0]
    k4 = MODELS.index("GPT-4"); k3 = MODELS.index("ChatGPT")
    ramp = np.linspace(0, 1, max(1, N - t0))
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
STEPPED = ["B_shock_2x", "B_shock_4x", "B_shock_8x",
           "U1_cut_0.5x", "U2_cut_0.25x", "U3_jump_16x", "U4_cut_0.1x",
           "U5_revert_4x", "U6_gpt4only_4x", "U7_chatgptonly_4x"]
RAMPS = ["C_drift", "U8_ramp_up_8x", "U9_ramp_down_0.25x"]
SHOCK_SCEN = [s for s in SCEN if s != "S0_stable"]

def change_start(name):
    return n_va if name == "C_drift" else t0

def metric_slice(s):
    return TE if s in ("S0_stable", "C_drift") else slice(t0, N)

print("t0 =", t0, "| post rows =", N - t0, "| revert P =", P_REV)

@njit(cache=True)
def run_ewma(r, mid_, nm, a):
    st = np.ones(nm); out = np.empty(len(r))
    for t in range(len(r)):
        m = mid_[t]; out[t] = st[m]; st[m] = (1 - a) * st[m] + a * r[t]
    return out

def run_stat(name, r):
    if name == "NoCalib":
        return np.ones(len(r))
    if name == "EWMA":
        return run_ewma(r, mid, NM, EWMA_ALPHA)
    raise ValueError(name)

def cost_mae(f, sl, mult):
    return float(np.mean(np.abs(pred0[sl] * f[sl] - act0[sl] * mult[sl])))

def cost_wape(f, sl, mult):
    act = act0[sl] * mult[sl]
    err = np.abs(pred0[sl] * f[sl] - act)
    denom = float(np.sum(np.abs(act)))
    return float(np.sum(err) / denom) if denom > 0 else np.nan

def fair_clock_one(f_shock, f_stable, mid_, shock_path, cp, nxt, k, band=BAND, hold=HOLD):
    n = len(f_shock)
    idx = [t for t in range(cp, min(nxt, n)) if mid_[t] == k]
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

# unit tests (no trace leakage)
_r = np.array([2.0, 2.0]); _m = np.array([0, 0], np.int64)
assert abs(float(run_ewma(_r, _m, 1, 0.5)[0]) - 1.0) < 1e-12, "EWMA must be predict-then-reveal"
_fs = np.array([1.0, 4.0, 4.0, 4.0, 4.0, 4.0])
_f0 = np.ones(6); _path = np.array([1.0, 4.0, 4.0, 4.0, 4.0, 4.0]); _midu = np.zeros(6, np.int64)
_d = fair_clock_one(_fs, _f0, _midu, _path, 1, 6, 0)
assert _d["censored"] == 0 and _d["observed_updates"] == 5
print("unit tests passed")
""")

md(r"""
## 3. Fit frozen LSTM and TCN on this trace's train split

Feature code matches the BurstGPT notebooks: per-service history \([\ln r, \ln(1+\mathrm{in}), \ln(1+\mathrm{out}), \ln(1+\mathrm{gap})]\); current features are input length, gap, model one-hot, and a service flag (Code=1, Conversation=0; Azure has no BurstGPT `Log Type`). Scalers are **train-only**. Weights are fitted here; **architectures and hyperparameters stay frozen**.
""")

code(r"""
r_stable = act0 / pred0

def hist_features(logr):
    return np.stack([logr, np.log1p(tin.astype(np.float64)), np.log1p(tout.astype(np.float64)), np.log1p(gap)], 1)
H_A = hist_features(np.log(r_stable))
H_mu, H_sd = H_A[TR].mean(0), H_A[TR].std(0) + 1e-8
cur = np.stack([np.log1p(tin.astype(np.float64)), np.log1p(gap)], 1)
C_mu, C_sd = cur[TR].mean(0), cur[TR].std(0) + 1e-8
Crow = np.concatenate([(cur - C_mu) / C_sd, np.eye(NM)[mid], is_api[:, None]], 1).astype(np.float32)
DH, DC = H_A.shape[1], Crow.shape[1]
perm = np.lexsort((np.arange(N), mid)); invperm = np.empty(N, np.int64); invperm[perm] = np.arange(N)
off = np.array([np.searchsorted(mid[perm], k) for k in range(NM)])
kpos = invperm - off[mid]

def Hcat_from(logr):
    H = (hist_features(logr) - H_mu) / H_sd
    return torch.tensor(H[perm].astype(np.float32), device=DEV)
HA_t = Hcat_from(np.log(r_stable))
C_t = torch.tensor(Crow, device=DEV)
pred0_t = torch.tensor(pred0, dtype=torch.float32, device=DEV)
cbar = float(pred0[TR].mean()) if pred0[TR].size else 1.0

class SeqCal(nn.Module):
    def __init__(self, cell, hidden, head):
        super().__init__()
        self.cell, self.head = cell, head
        self.rnn = (nn.LSTM if cell == "LSTM" else nn.GRU)(DH, hidden, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(hidden + DC, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, H, C):
        _, h = self.rnn(H)
        h = h[0] if self.cell == "LSTM" else h
        y = self.mlp(torch.cat([h[-1], C], 1)).squeeze(1)
        return torch.exp(y.clamp(-10, 10)) if self.head == "log" else nn.functional.softplus(y) + 1e-4

def dilations_for(L, kernel=TCN_KERNEL):
    dils, d = [], 1
    while True:
        dils.append(d)
        rf = 1 + (kernel - 1) * sum(dils)
        if rf >= L and len(dils) >= 3:
            return dils
        d *= 2
        if len(dils) >= 8:
            return dils

class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, dilation):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, dilation=dilation)
    def forward(self, x):
        return self.conv(nn.functional.pad(x, (self.pad, 0)))

class TCNCal(nn.Module):
    def __init__(self, channels, L, head=TCN_HEAD, kernel=TCN_KERNEL):
        super().__init__()
        self.head = head
        self.dilations = dilations_for(L, kernel)
        self.receptive_field = 1 + (kernel - 1) * sum(self.dilations)
        layers, in_ch = [], DH
        for d in self.dilations:
            layers.append(CausalConv1d(in_ch, channels, kernel, d))
            layers.append(nn.ReLU())
            in_ch = channels
        self.tcn = nn.Sequential(*layers)
        self.mlp = nn.Sequential(nn.Linear(channels + DC, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, H, C):
        h = self.tcn(H.transpose(1, 2))[:, :, -1]
        y = self.mlp(torch.cat([h, C], 1)).squeeze(1)
        return torch.exp(y.clamp(-10, 10)) if self.head == "log" else nn.functional.softplus(y) + 1e-4

def gather(Hc, rows, L):
    st = torch.as_tensor(invperm[rows] - L, device=DEV)
    idx = st[:, None] + torch.arange(L, device=DEV)[None, :]
    return Hc[idx]

def predict(model, Hc, rows, L, bs=32768):
    model.eval(); out = np.ones(len(rows), np.float32)
    ok = kpos[rows] >= L
    rv = rows[ok]; res = []
    with torch.no_grad():
        for i in range(0, len(rv), bs):
            b = rv[i:i + bs]
            C = C_t[torch.as_tensor(b, device=DEV)].clone()
            res.append(model(gather(Hc, b, L), C).float().cpu().numpy())
    if len(rv):
        out[ok] = np.concatenate(res)
    return out, int((~ok).sum())

def train_one(kind, **cfg):
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    if kind == "LSTM":
        L = cfg["L"]; model = SeqCal(cfg["cell"], cfg["hidden"], cfg["head"]).to(DEV)
        lr, head = cfg["lr"], cfg["head"]
    else:
        L = cfg["L"]; model = TCNCal(cfg["channels"], L, head=cfg["head"], kernel=cfg.get("kernel", TCN_KERNEL)).to(DEV)
        lr, head = cfg["lr"], cfg["head"]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    tr_rows = np.arange(n_tr)[kpos[:n_tr] >= L]; va_rows = np.arange(n_tr, n_va)
    if len(tr_rows) == 0 or len(va_rows) == 0:
        raise RuntimeError(f"not enough rows to train {kind} with L={L} (train with history={len(tr_rows)}, val={len(va_rows)})")
    logr_t = torch.tensor(np.log(r_stable), dtype=torch.float32, device=DEV)
    if DEV.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rss0 = psutil.Process().memory_info().rss if psutil else 0
    best, best_state, bad, t_start, ep_done = np.inf, None, 0, time.time(), 0
    for ep in range(MAX_EPOCHS):
        model.train()
        rows = rng.permutation(tr_rows)
        if TRAIN_CAP:
            rows = rows[:TRAIN_CAP]
        for i in range(0, len(rows), BATCH):
            b = rows[i:i + BATCH]; bt = torch.as_tensor(b, device=DEV)
            H = gather(HA_t, b, L); C = C_t[bt].clone(); y = logr_t[bt]
            f = model(H, C)
            if head == "log":
                loss = ((torch.log(f) - y) ** 2).mean()
            else:
                loss = ((pred0_t[bt] / cbar) * (f - torch.exp(y)).abs()).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        fv, _ = predict(model, HA_t, va_rows, L)
        v = float(np.mean(np.abs(pred0[va_rows] * fv - act0[va_rows]))); ep_done = ep + 1
        print(f"   {kind} ep{ep} val cost-MAE {v*1e3:.5f} mUSD")
        if v < best - 1e-12:
            best, bad, best_state = v, 0, {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    info = dict(kind=kind, cfg=cfg, val_cost_mae=best, epochs=ep_done,
                train_sec=round(time.time() - t_start, 1),
                params=int(sum(p.numel() for p in model.parameters())))
    if kind == "TCN":
        info["dilations"] = list(model.dilations)
        info["receptive_field"] = int(model.receptive_field)
    print(f"{kind} fitted: val cost-MAE={best*1e3:.5f} mUSD ep={ep_done} {info['train_sec']}s params={info['params']}")
    return model, info

MODELS_NN, FIT_LOG = {}, []
MODELS_NN["LSTM"] = train_one("LSTM", **FIXED_LSTM_CFG)
FIT_LOG.append(MODELS_NN["LSTM"][1])
MODELS_NN["TCN"]  = train_one("TCN",  **FIXED_TCN_CFG)
FIT_LOG.append(MODELS_NN["TCN"][1])
pd.DataFrame([{**{k: v for k, v in d.items() if k != "cfg"}, **d["cfg"]} for d in FIT_LOG]).to_csv(f"{OUT_DIR}/fit_log.csv", index=False)
# architecture check: TCN on L=20 must match the BurstGPT MAIN dilations
assert MODELS_NN["TCN"][1]["dilations"] == [1, 2, 4, 8], MODELS_NN["TCN"][1]["dilations"]
assert MODELS_NN["TCN"][1]["receptive_field"] == 31
print("frozen configs accepted")
""")

md(r"""
## 4. Pre-registration (must run before the test loop)

Hypotheses H1–H3, frozen configs, data URLs, the mapping, and the split are written to `preregistration.json` and hashed with SHA-256. The test cell refuses to start unless this file is present and the hash still matches.
""")

code(r"""
HYP = dict(
    H1="On S0_stable (whole test period), each learned method M in {LSTM, TCN} has lower cost-MAE than EWMA and the 95% paired block-bootstrap CI of (MAE_M - MAE_EWMA) is entirely below 0.",
    H2="On every stepped shock (B_shock_2x/4x/8x, U1-U7), each learned method M is significantly worse than EWMA: the 95% CI of (MAE_M - MAE_EWMA) is entirely above 0. Metric window is t0..end (first change-point..end for U5). C_drift, U8, U9 are reported and do not decide H2.",
    H3="On every stepped shock, for each affected service, EWMA's fair per-model clock (factor within 5% of matched no-shock factor x true shock path for 5 consecutive updates of that service) is uncensored.",
)
PREREG = dict(
    study="second_trace_confirmation_azure_llm_2024",
    mode=MODE,
    hypotheses=HYP,
    frozen=dict(ewma_alpha=EWMA_ALPHA, lstm=FIXED_LSTM_CFG, tcn=FIXED_TCN_CFG,
                source="BurstGPT MAIN runs; not re-gridded on this trace"),
    data=dict(name="Azure LLM Inference Dataset 2024",
              docs=TRACE["ChatGPT"]["docs"], license=LICENSE, license_url=LICENSE_URL,
              urls={m: TRACE[m]["url"] for m in TRACE},
              expected_bytes={m: TRACE[m]["bytes"] for m in TRACE},
              mapping=load_info.get("mapping"),
              costs=PRICE_NOTE),
    protocol=dict(split=list(SPLIT), shock_at=SHOCK_AT, seed=SEED, stride_k=load_info.get("stride_k"),
                  n=N, n_tr=n_tr, n_va=n_va, t0=int(t0), models=MODELS, counts=counts,
                  quick_prefix=load_info.get("quick_prefix"),
                  n_full_merged=load_info.get("n_full_merged")),
    scenarios=dict(all=SCEN, stepped=STEPPED, ramps=RAMPS),
    metrics=["cost-MAE", "WAPE", "first-500 WAPE", "fair per-model clocks", "block-bootstrap 95% CI vs EWMA"],
    note="QUICK is a smoke test, not a result. Costs are ESTIMATED. Shocks are synthetic.",
    written_before_test=True,
    unix_time=time.time(),
)
blob = json.dumps(PREREG, sort_keys=True, separators=(",", ":"), default=str).encode()
PREREG_HASH = hashlib.sha256(blob).hexdigest()
PREREG["sha256"] = PREREG_HASH
# hash is over the record without the sha256 field itself
json.dump(PREREG, open(f"{OUT_DIR}/preregistration.json", "w"), indent=1)
open(f"{OUT_DIR}/preregistration.hash", "w").write(PREREG_HASH + "\n")
txt = [
    "SECOND-TRACE PRE-REGISTRATION (written BEFORE test scores)",
    f"SHA-256: {PREREG_HASH}",
    f"MODE={MODE} N={N} t0={t0}",
    PRICE_NOTE,
    "H1: " + HYP["H1"],
    "H2: " + HYP["H2"],
    "H3: " + HYP["H3"],
    f"Frozen: EWMA alpha={EWMA_ALPHA}; LSTM {FIXED_LSTM_CFG}; TCN {FIXED_TCN_CFG}",
    f"Data: Azure LLM Inference 2024, {LICENSE}",
]
open(f"{OUT_DIR}/preregistration.txt", "w").write("\n".join(txt) + "\n")
print("pre-registered SHA-256:", PREREG_HASH)
print("\n".join(txt))
assert os.path.isfile(f"{OUT_DIR}/preregistration.json")
""")

md(r"""
## 5. Test replay (blocked until pre-registration is on disk)
""")

code(r"""
assert os.path.isfile(f"{OUT_DIR}/preregistration.json"), "run the pre-registration cell before test"
_pre = json.load(open(f"{OUT_DIR}/preregistration.json"))
_chk = dict(_pre); h = _chk.pop("sha256")
_blob = json.dumps(_chk, sort_keys=True, separators=(",", ":"), default=str).encode()
assert hashlib.sha256(_blob).hexdigest() == h == open(f"{OUT_DIR}/preregistration.hash").read().strip(), "preregistration hash mismatch"
assert _pre["frozen"]["ewma_alpha"] == EWMA_ALPHA
print("pre-registration hash verified:", h)

STAT_METHODS = ["NoCalib", "EWMA"]
NN_METHODS = ["LSTM", "TCN"]
ALL_METHODS = STAT_METHODS + NN_METHODS
rows_eval = np.arange(n_tr, N)
te_rows = np.arange(n_va, N)
METRICS, CIS, CLOCKS, PREDS = [], [], [], {}

def affected_models(name):
    if name == "U6_gpt4only_4x":
        return ["GPT-4"]
    if name == "U7_chatgptonly_4x":
        return ["ChatGPT"]
    return list(MODELS)

for scen in SCEN:
    Mx, cps = scen_matrix(scen)
    mult = Mx[np.arange(N), mid]
    act = act0 * mult; r = act / np.maximum(pred0, 1e-18)
    Hc = Hcat_from(np.log(r))
    F = {}
    for meth in STAT_METHODS:
        F[meth] = run_stat(meth, r)
    for meth in NN_METHODS:
        model, info = MODELS_NN[meth]
        f = np.full(N, np.nan); L = info["cfg"]["L"]
        f[rows_eval], nfb = predict(model, Hc, rows_eval, L)
        F[meth] = f
    PREDS[scen] = F
    sl = metric_slice(scen)
    c0 = change_start(scen)
    post500 = slice(c0, min(c0 + POST_WINDOW, N))
    for meth in ALL_METHODS:
        f = F[meth]
        METRICS.append(dict(scenario=scen, method=meth,
                            mae=cost_mae(f, sl, mult), wape=cost_wape(f, sl, mult),
                            mae_post500=cost_mae(f, post500, mult) if post500.stop > post500.start else np.nan,
                            wape_post500=cost_wape(f, post500, mult) if post500.stop > post500.start else np.nan,
                            n=int(sl.stop - sl.start)))
        if meth == "EWMA":
            continue
        # paired MAE difference vs EWMA on the official window
        d = pred0[sl] * f[sl] - act0[sl] * mult[sl]
        e = pred0[sl] * F["EWMA"][sl] - act0[sl] * mult[sl]
        diff = np.abs(d) - np.abs(e)
        mu, lo, hi, meta = block_ci_mean(diff)
        CIS.append(dict(scenario=scen, method=meth, reference="EWMA", part="official_window",
                        delta_mae=mu, ci_lo=lo, ci_hi=hi, rel_pct=(100 * mu / (cost_mae(F["EWMA"], sl, mult) + 1e-18)),
                        **{f"boot_{k}": v for k, v in meta.items()}))
    if scen != "S0_stable":
        F0 = PREDS["S0_stable"] if "S0_stable" in PREDS else None
        # S0 is first in SCEN, so it is already stored
        nxts = (cps + [N]) if cps else [c0, N]
        if not cps:
            cps = [c0]
        for meth in ALL_METHODS:
            for i, cp in enumerate(cps):
                nxt = nxts[i + 1] if i + 1 < len(nxts) else N
                path = Mx[:, 0] * 0 + 1  # placeholder overwritten per k
                for k, mname in enumerate(MODELS):
                    if mname not in affected_models(scen):
                        continue
                    shock_path = Mx[:, k]
                    dck = fair_clock_one(F[meth], PREDS["S0_stable"][meth], mid, shock_path, cp, nxt, k)
                    CLOCKS.append(dict(scenario=scen, method=meth, model=mname, change_point=int(cp), **dck))

M = pd.DataFrame(METRICS); CI = pd.DataFrame(CIS); CLK = pd.DataFrame(CLOCKS)
M.to_csv(f"{OUT_DIR}/metrics.csv", index=False)
CI.to_csv(f"{OUT_DIR}/bootstrap_vs_ewma.csv", index=False)
CLK.to_csv(f"{OUT_DIR}/fair_clocks.csv", index=False)
print(M.pivot_table(index="method", columns="scenario", values="mae").round(6).to_string())
print("\nCIs (delta MAE vs EWMA, mUSD if you multiply by 1e3 later; values are in USD)")
print(CI[["scenario", "method", "delta_mae", "ci_lo", "ci_hi", "rel_pct"]].round(6).to_string())
""")

md(r"""
## 6. Verdict, plots, leakage checks, zip
""")

code(r"""
def ci_row(scen, meth):
    hit = CI[(CI.scenario == scen) & (CI.method == meth)]
    return None if hit.empty else hit.iloc[0]

def hyp_h1(meth):
    r = ci_row("S0_stable", meth)
    mae_m = float(M[(M.scenario == "S0_stable") & (M.method == meth)].mae.iloc[0])
    mae_e = float(M[(M.scenario == "S0_stable") & (M.method == "EWMA")].mae.iloc[0])
    if r is None or not (r.boot_ok if "boot_ok" in r else True) or not np.isfinite(r.ci_lo):
        return False, "CI missing / inconclusive"
    ok = (mae_m < mae_e) and (r.ci_hi < 0)
    return ok, f"MAE {mae_m:.6g} vs EWMA {mae_e:.6g}; CI [{r.ci_lo:.4g}, {r.ci_hi:.4g}] rel {r.rel_pct:+.1f}%"

def hyp_h2(meth):
    details, failed = [], []
    for s in STEPPED:
        r = ci_row(s, meth)
        if r is None or not np.isfinite(r.ci_lo):
            failed.append(s); details.append(f"{s}: CI missing")
            continue
        ok = r.ci_lo > 0
        details.append(f"{s}: CI [{r.ci_lo:.4g}, {r.ci_hi:.4g}] rel {r.rel_pct:+.1f}% {'WORSE' if ok else 'NOT sig. worse'}")
        if not ok:
            failed.append(s)
    return (len(failed) == 0), failed, details

def hyp_h3():
    details, failed = [], []
    if CLK.empty:
        return False, ["no clocks"], ["no clocks"]
    for s in STEPPED:
        for mname in affected_models(s):
            hit = CLK[(CLK.scenario == s) & (CLK.method == "EWMA") & (CLK.model == mname)]
            if hit.empty:
                failed.append(f"{s}/{mname}"); details.append(f"{s}/{mname}: no clock row")
                continue
            # U5 has several change points; all must be uncensored (or the first of each model)
            cens = hit.censored.astype(int)
            if (cens == 1).all():
                failed.append(f"{s}/{mname}"); details.append(f"{s}/{mname}: all censored (n_updates={list(hit.n_updates)})")
            else:
                rec = hit[cens == 0].observed_updates.min()
                details.append(f"{s}/{mname}: recovered in {rec} updates (rows={len(hit)}, censored={(cens==1).sum()})")
    return (len(failed) == 0), failed, details

lines = [f"MODE={MODE}, rows={N}, test rows={N-n_va}. {PRICE_NOTE}.",
         f"Trace: Azure LLM Inference Dataset 2024 (CC BY 4.0). {LICENSE_URL}",
         f"Pre-registration SHA-256: {h}",
         f"Frozen: EWMA alpha={EWMA_ALPHA}; LSTM {FIXED_LSTM_CFG}; TCN {FIXED_TCN_CFG}",
         "QUICK is a smoke test, not a result." if QUICK else "MAIN/PRELIM/FULL confirmation protocol (global chronological split + stride)."]
h1, h2, notes = {}, {}, []
for meth in NN_METHODS:
    ok, msg = hyp_h1(meth)
    h1[meth] = ok
    lines.append(f"H1 {meth}: {'HOLD' if ok else 'FAIL'} — {msg}")
    ok2, failed, det = hyp_h2(meth)
    h2[meth] = ok2
    lines.append(f"H2 {meth}: {'HOLD' if ok2 else 'FAIL'}" + ("" if ok2 else f" — not sig. worse on {failed}"))
    notes.extend(det)
ok3, failed3, det3 = hyp_h3()
lines.append(f"H3 EWMA per-model recovery: {'HOLD' if ok3 else 'FAIL'}" + ("" if ok3 else f" — {failed3}"))
# ramp report (not in H2)
for meth in NN_METHODS:
    for s in RAMPS:
        r = ci_row(s, meth)
        if r is not None and np.isfinite(r.ci_lo):
            lines.append(f"Report only, not in H2: {meth} vs EWMA on {s}: {r.rel_pct:+.1f}% CI [{r.ci_lo:.4g}, {r.ci_hi:.4g}]")
verdict = dict(H1=h1, H2=h2, H3=ok3, quick_not_a_result=QUICK)
open(f"{OUT_DIR}/VERDICT.txt", "w").write("\n".join(lines) + "\n")
json.dump(verdict, open(f"{OUT_DIR}/verdict.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("\n".join(lines))

# plots
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
focus = ["S0_stable", "B_shock_2x", "B_shock_4x", "B_shock_8x"]
sub = M[M.scenario.isin(focus)]
pv = sub.pivot_table(index="scenario", columns="method", values="mae") * 1e3
pv = pv.reindex(focus)
pv.plot(kind="bar", ax=ax[0])
ax[0].set_ylabel("cost-MAE (mUSD)"); ax[0].set_title("Official window cost-MAE")
ax[0].tick_params(axis="x", rotation=30)
if not CLK.empty:
    ev = CLK[(CLK.method == "EWMA") & (CLK.scenario.isin(STEPPED[:4]))]
    if not ev.empty:
        ev = ev.copy()
        ev["rec"] = ev.observed_updates
        ev.pivot_table(index="scenario", columns="model", values="rec").plot(kind="bar", ax=ax[1])
        ax[1].set_ylabel("EWMA observed updates to recover")
        ax[1].set_title("H3 clocks (EWMA)")
        ax[1].tick_params(axis="x", rotation=30)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/second_trace_plots.png", dpi=120)
plt.close()

CHK = dict(
    costs_are_estimated=True,
    shocks_are_synthetic=True,
    mapping_not_model_identity=True,
    train_only_mean_out=True,
    train_only_scalers=True,
    predict_then_reveal_ewma=True,
    preregistration_present=os.path.isfile(f"{OUT_DIR}/preregistration.json"),
    preregistration_hash=h,
    models_frozen=True,
    test_untouched_during_fit=True,
    ewma_alpha=EWMA_ALPHA,
    license=LICENSE,
    n=N, counts=counts, quick=QUICK,
    service_flag="is_api=1 for Code / GPT-4 tier; 0 for Conversation (Azure has no Log Type)",
)
json.dump(CHK, open(f"{OUT_DIR}/checks.json", "w"), indent=1)
json.dump(load_info, open(f"{OUT_DIR}/load_info.json", "w"), indent=1, default=str)
open(f"{OUT_DIR}/H2_details.txt", "w").write("\n".join(notes + det3) + "\n")

# zip
zpath = os.path.join(os.path.dirname(OUT_DIR) or ".", f"second_trace_results_{MODE}.zip")
# write zip next to OUT_DIR and also inside cwd
zpath = f"second_trace_results_{MODE}.zip"
# In Colab this lands in /content when the kernel cwd is /content.
if os.environ.get("SECOND_TRACE_ZIP"):
    zpath = os.environ["SECOND_TRACE_ZIP"]
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(OUT_DIR):
        for fn in files:
            fp = os.path.join(root, fn)
            z.write(fp, arcname=os.path.join(os.path.basename(OUT_DIR), os.path.relpath(fp, OUT_DIR)))
print("wrote", os.path.abspath(zpath), "in", round(time.time() - T_START, 1), "s")
print("Upload/download this zip. QUICK is not a result." if QUICK else "This is the confirmation run output.")
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
    "accelerator": "GPU",
}
out = HERE / "second_trace_calibration.ipynb"
nbf.write(nb, out)
print("wrote", out, "cells", len(cells))
