# Adaptive-EWMA repairs vs plain EWMA (Colab notebook)

**File to open in Colab:** `adaptive_repair.ipynb`

This notebook tests whether pre-registered repairs to Trigg–Leach adaptive EWMA beat plain per-model EWMA on BurstGPT cost calibration, using *fair* per-model recovery clocks. It does not modify anything under `lstm_calibration/`, `tcn_calibration/`, or the omega directories.

## Question
Can a simple repair of adaptive EWMA recover faster after labelled API price shocks than plain EWMA, without being significantly worse when prices are stable?

**Official reference:** plain per-model EWMA, with α chosen on stable validation cost-MAE only.

**Promotion candidates:** R1 magnitude-aware adaptive (log), R2 matched raw vs log adaptive, R3 adaptive plus a minimum fast window. Legacy AdaptiveEWMA (archived Trigg–Leach in log space), LogEWMA, MovingAvg and NoCalib are scored for reference but are not candidates.

**Pass rule** (written to `preregistration.json` after validation selection and *before* any test score):

1. Not significantly worse than EWMA on stable-test cost-MAE (95% CI of (repair − EWMA) has `ci_lo ≤ 0`).
2. First-500 post-shock WAPE improves by ≥ 5% relative, averaged equally over B 2×/4×/8×, C drift, and U1–U9.
3. No shock scenario is significantly worse on first-500 WAPE.

If a required CI cannot be computed, the repair is not promoted.

## How to run it (you run it yourself)

1. Open `adaptive_repair.ipynb` in Google Colab. A **CPU** runtime is enough (there is no neural net).
2. In the first code cell, set `MODE`:
   - `QUICK` — 10k rows. Smoke test only. About 1–3 minutes on CPU (2–5 minutes if the data still has to download). **Do not quote its verdict.**
   - `PRELIM` — 100k rows. About 3–8 minutes on CPU.
   - `MAIN` — 1M rows (the recommended run). About 10–25 minutes on CPU.
   - `FULL` — BurstGPT files 1+2 (≈5.19M). Optional; about 45–90 minutes on CPU.

   These times are estimates, not T4 measurements. `DEBUG` is accepted as an alias of `QUICK`.
3. Click Run all. **There is nothing to upload.** The data downloads from the official BurstGPT GitHub release. There are no paid API calls.
4. At the end you get `adaptive_repair_results_<MODE>.zip` in the output folder. It contains metrics, bootstrap CIs, fair clocks, the legacy recovery table, the pre-registration file, the R4 validation sensitivity table, leakage checks, plots and `VERDICT.txt`.

## Data (what is real and what isn't)

- **Real:** BurstGPT (HPMLL, CC-BY-4.0, KDD 2025, arXiv 2401.17644). Azure OpenAI ChatGPT and GPT-4 requests with real timestamps and token counts. The notebook uses the `without_fails` files.
- **Estimated, not invoices:** cost = tokens × OpenAI 2023 public list price (gpt-3.5-turbo $0.0015/$0.002 per 1K in/out, 13 Jun 2023; gpt-4-8k $0.03/$0.06 per 1K, GPT-4 launch).
- **Synthetic, labelled:** test-period multipliers S0 (stable), B 2×/4×/8×, C 1→4× drift, U1–U9, applied only in the test period. Repair *settings* may also use mid-validation 3× and 1/3 shocks, which never touch the test slice.

The protocol is chronological 70/15/15, predict-then-reveal, per-model multipliers. The ratio is r = estimated actual / uncorrected prediction.

## Metrics

- **Fair observed-update clock (per model):** number of that model's bills after a change until its factor is within 5% (multiplicative) of (the same method's matched no-shock factor × the true shock path) for 5 consecutive updates.
- **Fair global-request clock:** the global offset of the same event, with a censor flag if it never happens.
- **Cost-MAE and WAPE** on the stable test period and on the first 500 global requests after the change, with paired block-bootstrap 95% CIs versus plain EWMA.
- **LEGACY** pooled mixed-model recovery (the old rolling |log-error| crossing) is saved and labelled as such. It is not used to promote a method.

## Caveats you should state

- Costs are estimated; shocks are simulated; there is one trace family and two models.
- Bills are assumed to arrive immediately, with no billing delay. A model with no recent bills cannot show a price change.
- First-500 WAPE on C_drift / U8 / U9 measures early tracking of a ramp, not a step recovery.
- A `QUICK` run is a smoke test, not a result. GPT-4 bills can be scarce enough there for clocks to be censored.
- This notebook does not run a router; the official metrics are cost-MAE, WAPE and the fair clocks.

## Other files

- `build_adaptive_repair_nb.py` rebuilds the notebook. It writes only inside this folder.
- `smoke_quick_*` come from a CPU, 10k-row test on this machine. **They are smoke-test outputs, not results.**
