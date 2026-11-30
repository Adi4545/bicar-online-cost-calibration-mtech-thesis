# Cost-predictor comparison (RidgeCV vs alternatives)

**File to open in Colab:** `cost_predictor_cmp.ipynb`

This notebook tests whether a constant per-model baseline, LightGBM, ExtraTrees, or kNN beats BiCaR's current log-cost RidgeCV head (TF-IDF + lexical features). The quality predictor, budget controller, and calibrator stay fixed: ExtraTrees quality, pacing + hard cap (η = 0.08, cap margin 0.10), and per-model EWMA (β = 0.10).

## Pass rule (frozen before test)

Domain is the unit of replication on 13-fold leave-one-domain-out. A challenger is **better** only if both hold:

1. **WAPE** (primary): the 95% paired-bootstrap CI of (challenger WAPE − RidgeCV WAPE) has `ci_hi < 0`, and the Holm–Bonferroni-adjusted one-sided bootstrap p-value is < 0.05 (Holm across the four challengers).
2. **Router quality is not significantly worse:** the 95% CI of matched-spend quality difference (challenger − RidgeCV, pp) has `ci_hi ≥ 0`.

A `QUICK` or `SMOKE` verdict is a sanity check, not a result.

## How to run

1. Open the notebook in Google Colab. A **CPU** runtime is enough. No paid API calls.
2. Leave `MODE` on **`MAIN`**. Click Run all.
3. Upload `cost_predictor_results_MAIN.zip`.

Estimated Colab CPU time: **20–45 minutes** for `MAIN` (plus a few minutes on the first data download). `QUICK` is about 8–15 minutes. These are estimates, not timed T4 runs.

xRouteBench-Generic is downloaded from Hugging Face at pinned revision `ea4b6e1b29d9a734f55f0a637baf326bad6aa681` unless `XRB_DATA_DIR` already contains the three parquet files.

## Other files

- `build_cost_predictor_nb.py` rebuilds the notebook. It writes only inside this folder.
- Local `results_SMOKE` / `results_QUICK` and their zips, if present, are sanity checks. **They are not results.**

## Caveats

- Costs are token × list price, not invoices.
- Stationary list prices only; price-shock tests belong to the calibrator comparison.
- One traffic family. Held-out domains were used in earlier research.
- The hard cap can still overshoot if the pre-call bound is far too low, until EWMA catches up.
