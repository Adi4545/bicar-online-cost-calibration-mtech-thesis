# TCN vs EWMA cost calibration: Colab notebook

**File to open in Colab:** `tcn_calibration.ipynb`

This is a follow-up to the LSTM vs EWMA notebooks. It adds a small causal TCN calibrator and compares it to EWMA on the same BurstGPT replay. Existing files under `lstm_calibration/` are not modified.

## What question it answers
Can a small temporal convolutional network (causal dilated conv, kernel 3, a short stack whose receptive field covers the history window) correct LLM cost predictions better than EWMA when prices are stable, without being significantly worse after price shocks?

The official learned method is the **validation-selected TCN** (no shock augmentation). `TCN-shockAug` uses the same training augmentation as `LSTM-shockAug` and is reported only. The LSTM baseline is the previously chosen config `hidden=16, L=50, lr=0.001, head=direct`, not re-gridded.

**Pass rule (written into `preregistration.json` before any test scenario is scored):**
1. On stable test prices, TCN cost-MAE is lower than EWMA and the 95% paired block-bootstrap CI of (TCN MAE − EWMA MAE) is entirely below 0.
2. On every shock scenario (B 2×/4×/8×, C drift, U1–U9), TCN is not significantly worse than EWMA (CI not entirely above 0).

Otherwise the verdict is FAIL.

## How to run it (you run it yourself)
1. Open the notebook in Google Colab. Go to Runtime → Change runtime type → **T4 GPU**.
2. In the first code cell, set `MODE`:
   - `QUICK` uses 10k rows and a 1-point TCN grid (channels=16, window=20, lr=1e-3). It's a smoke test only. A CPU smoke run on this machine finished in about 1 minute; a T4 should be similar or a bit faster.
   - `PRELIM` uses 100k rows and the full TCN grid, roughly 15–30 minutes on a T4.
   - `MAIN` uses 1M rows (the recommended run), roughly 45–90 minutes on a T4.
   - `FULL` uses all usable rows of BurstGPT files 1+2 (≈5.19M, 121 days), roughly 2–5 hours on a T4.

   These times are estimates. They have not been measured on a T4. `DEBUG` is accepted as an alias of `QUICK`.
3. Click Run all. **There's nothing to upload.** The data downloads from the official BurstGPT GitHub release. There are no paid API calls.
4. At the end you get a zip, `tcn_results_<MODE>.zip`. It contains the metrics, bootstrap CIs, recovery times, the pre-registration file, a leakage check, a plot and `VERDICT.txt`.

## Data (what is real and what isn't)
- **Real:** BurstGPT (HPMLL, CC-BY-4.0, KDD 2025 paper, arXiv 2401.17644). Azure OpenAI ChatGPT and GPT-4 requests with real timestamps and input/output token counts. The notebook uses the `without_fails` files.
- **Estimated, not invoices:** cost is tokens × OpenAI 2023 public list price (gpt-3.5-turbo $0.0015/$0.002 per 1K in/out, from OpenAI's 13 Jun 2023 post; gpt-4-8k $0.03/$0.06 per 1K, the GPT-4 launch price).
- **Synthetic, and labelled as such:** the price jumps of 2×, 4× and 8× (Experiment B), a 1→4× gradual drift (Experiment C), and the U1–U9 held-out shapes, all applied only in the test period. One extra TCN (and LSTM) variant is trained with labelled random price-multiplier augmentation (probability 0.5, one step, multiplier log-uniform on [0.25×, 10×]).

## Method in one paragraph
The base prediction is input tokens × price plus the training-set average output length × price. Every method outputs a correction factor before it sees the bill, and then the true (estimated) cost is revealed. The data is split by time into 70% train, 15% validation and 15% test. The TCN sees only past requests of the same model, plus information known before the request: the current input length, the time gap, the model and the log type. Dilations are 1, 2, 4, … until the receptive field covers the chosen window L. The grid (channels 16/32, window 20/50, lr 1e-3/1e-4; 1 point in QUICK) is selected on validation cost-MAE, then frozen.

## Caveats you should state if you use it
- With stable prices, "calibration" here is really predicting output length. A small or no gain there is expected.
- Bills are assumed to arrive right after each request, with no billing delay.
- There's one trace, two models and one test window. Costs are estimated and the shocks are synthetic.
- A QUICK run is a smoke test, not a result. Do not quote its verdict.
- This notebook does not include the spending-only router from the first LSTM notebook. The official metric is cost-MAE with block-bootstrap CIs.

## Other files
- `build_tcn_notebook.py` rebuilds the notebook from source. It only reads the LSTM builders; it does not write to `lstm_calibration/`.
- `smoke_tcn_debug_*` come from a CPU, 10k-row, 2-epoch test. **They're smoke-test outputs, not results.**
