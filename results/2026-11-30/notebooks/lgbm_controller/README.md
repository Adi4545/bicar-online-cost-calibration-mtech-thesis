# LightGBM spend forecast inside the BiCaR budget controller

**File to open in Colab:** `lgbm_controller.ipynb`

This notebook tests whether a LightGBM remaining-spend forecast improves the BiCaR budget controller when pacing and a hard cap stay in place as safety layers. It does not modify any repository worktree, omega directory, or other `bicar_final` folder.

## Question

Does C3 (pacing + hard cap + LightGBM remaining-stream cost forecast, used to set λ) raise quality at matched spend versus C2 (pacing + hard cap only), without a higher budget-overrun rate?

## Controllers

All five use the same per-model EWMA cost calibrator (β = 0.10).

| id | what it is |
|---|---|
| C0 | Current dual update, η = 0.08: λ ← clip(λ + η(c_obs − b)/bscale, 0, 200) |
| C1 | Pacing: λ is updated from spent-so-far versus budget × fraction of requests done |
| C2 | C1 + hard cap: only models whose calibrated cost × (1 + margin) fits the remaining budget; else cheapest fitting, else refuse |
| C3 | C2 + LightGBM forecast of remaining-stream average cost (pre-call features only) |
| C4 | C2 with η chosen on source validation |

## Harness reused (read only)

`omega85_colab_FINAL.ipynb` / `omega85_pacer_fix` / `matched_step_check.ipynb` / `bpr_combined_experiment.ipynb`:

- Router score q̂ − λ ĉ / bscale, bscale = b − mean(min ĉ)
- ExtraTrees quality + RidgeCV log-cost on lexical + TF-IDF SVD features
- xRouteBench-Generic, pinned revision `ea4b6e1b29d9a734f55f0a637baf326bad6aa681`
- Budget grid BFS = [0.10, 0.20, 0.35, 0.50, 0.70] from ex-ante forecast costs
- 4× shock: the `train_shock` *up* set (top-4 quality/cost efficiency models on source train). The 0.25× down-set is not applied. Chosen models are written to `preregistration.json` before any held-out score

**Domain split (locked, not LODO):** alphabetical every third domain is held out: `aime_2020_2024`, `commonsense_qa`, `human_eval`, `mmlu`, `squad`. The other eight are SOURCE. All settings are selected on source validation only.

## Pass rule (frozen before test)

C3 is promoted only if all of the following hold on held-out domains:

1. Quality is not significantly worse than C2: 95% paired bootstrap CI of matched-spend quality difference (C3 − C2, pp), units = domain (scenarios averaged), has `ci_lo ≥ 0`.
2. The point estimate of that difference is at least **+0.50 pp**.
3. Overrun rates (spend/budget > 100% and > 105%), cells = domain × budget × scenario, are both no higher than C2.

## How to run (you run it yourself)

1. Open `lgbm_controller.ipynb` in Google Colab. A **CPU** runtime is enough.
2. Set `MODE` in the first code cell to `MAIN` (recommended). `QUICK` is a shorter real-data check; `SMOKE` is synthetic.
3. Click Run all. No paid API calls. Data downloads from Hugging Face unless `XRB_DATA_DIR` already contains the three xRouteBench parquet files.
4. Upload `lgbm_controller_results_MAIN.zip`.

Estimated Colab CPU time: **15–30 minutes** for `MAIN` (plus a few minutes on the first data download). `QUICK` is about 3–8 minutes. These are estimates, not timed T4 runs.

A `QUICK` or `SMOKE` verdict is a sanity check, not a result.

## Caveats

- Costs are token × list price, not invoices. The 4× shock is simulated.
- The hard cap can still overshoot after an unseen 4× jump if the pre-call bound is far too low, until EWMA catches up.
- One traffic family. The held-out domains have been used in earlier research, so this is not a globally unused family.
- Forecast target is the remaining-stream mean true cost across models (policy-independent), logged under C2 on source validation.

## Other files

- `build_lgbm_controller_nb.py` rebuilds the notebook. It writes only inside this folder.
- `smoke_quick_*` come from a CPU synthetic smoke test on this machine. **They are not results.**
