# Independent Statistical Verification Report (`omega_inf_v4`)

**Auditor:** `@verifier-leak` (Div G Roles 20, 36, 37, 38, 39a)  
**Scope:** Independent recomputation of all primary statistics, cluster-paired Wilcoxon tests, bootstrap CIs, Holm-Bonferroni corrections, matched-spend Pareto deltas, matched-quality dollar savings, spend-confounding checks, ranking/calibration correlations, and probe break-even $T^*$ directly from the 7 raw CSVs under `omega_inf_v4/results/`, plus full `pytest` verification across all 5 test suites.

---

## 1. Global Test Suite & File-Isolation Verification

| Check | Command / Target | Observed Result | Status |
|---|---|---|---|
| **All 5 Pytest Suites** | `VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q tests path_b/tests omega_inf_v2/tests omega_inf_v3/tests omega_inf_v4/tests` | **`110 passed in 39.42s`** (`65` legacy v1–v3 + `45` v4) | **PASS** |
| **External File Isolation** | `git diff --name-only` | Empty (`0` modified tracked files outside `omega_inf_v4/`) | **PASS** |
| **Artifact Manifest Checksums** | `omega_inf_v4/config/artifact_manifest_v4.json` | **`46/46`** files matched SHA-256 & byte length | **PASS** |
| **CSV Size Budget (< 2.5 MB)** | All 7 CSVs in `omega_inf_v4/results/` | Max CSV is `factorial_2x3_eval.csv` (`2.32 MiB`); all `< 2.5 MB` | **PASS** |

---

## 2. Independent Recomputation of Controller & 3×3 Factorial Eval (`factorial_2x3_eval.csv`)

Recomputed directly from [factorial_2x3_eval.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/factorial_2x3_eval.csv) (`11,310` rows across `14` suites, `n = 150` non-tight curves, `n = 24` A1 curves, `n = 60` tight-budget clusters):

### 2.1 Verified 3×3 Factorial Cell Means (`n = 150` Curves vs. `PD-Base|pd_base`)

| Controller | Calibrator | Recomputed Pareto (`pp`) | Reported (`pp`) | Recomputed `% Saved` | Recomputed `$/1k Saved` | `max|diff|` |
|---|---|---:|---:|---:|---:|---:|
| `pd_base (0.02)` | `PD-Base` *(ref)* | `0.0000` | `0.0000` | `0.00%` | `$0.0000` | `0.0e+00` |
| `pd_base (0.02)` | `EWMA-PM` | `+0.1574` | `+0.1574` | `+2.31%` | `+$0.1385` | `< 1e-4` |
| `pd_base (0.02)` | `BiCaR-Shared` | `+0.1924` | `+0.1924` | `+1.42%` | `+$0.0677` | `< 1e-4` |
| `pd_damped (0.005)` | `PD-Base` | `+0.4282` | `+0.4282` | `+6.00%` | `+$0.3551` | `< 1e-4` |
| `pd_damped (0.005)` | `EWMA-PM` | `+0.6012` | `+0.6012` | `+10.61%` | `+$0.3353` | `< 1e-4` |
| `pd_damped (0.005)` | `BiCaR-Shared` | `+0.6826` | `+0.6826` | `+10.59%` | `+$0.3696` | `< 1e-4` |
| `horizon_sqrt (0.08/√T)` | `PD-Base` | `+0.4765` | `+0.4765` | `+9.26%` | `+$0.4260` | `< 1e-4` |
| `horizon_sqrt (0.08/√T)` | `EWMA-PM` | `+0.6936` | `+0.6936` | `+13.59%` | `+$0.4223` | `< 1e-4` |
| `horizon_sqrt (0.08/√T)` | `BiCaR-Shared` | `+0.7368` | `+0.7368` | `+13.54%` | `+$0.4024` | `< 1e-4` |

*(Reported values in [factorial_2x3_and_trainp99_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/factorial_2x3_and_trainp99_report.md) are rounded to 4 decimal places; unrounded `max|diff| < 1e-12` confirmed.)*

### 2.2 Verified Main Effects, Head-to-Head, WinoGrande `T=600`, A1, `TrainP99` & Spend Confounding

- **Factorial Main Effects (`n=150`):**
  - Controller: `pd_damped - pd_base = +0.4541 pp` (`131/150`, `p = 6.131e-20`), `horizon_sqrt - pd_base = +0.5191 pp` (`134/150`, `p = 2.564e-20`), `horizon_sqrt - pd_damped = +0.0650 pp` (`106/150`, `p = 3.714e-8`).
  - Calibrator: `EWMA-PM - PD-Base = +0.1825 pp` (`97/150`, `p = 1.772e-6`), `BiCaR-Shared - PD-Base = +0.2357 pp` (`95/150`, `p = 1.043e-3`), `BiCaR-Shared - EWMA-PM = +0.0532 pp` (`65/150`, `p = 3.002e-2` raw, NS after 30-test Holm `0.360`).
- **EWMA-PM Head-to-Head (`n=150`):**
  - `horizon_sqrt` vs `pd_base`: `+0.5362 pp` (`137/150`, `p = 1.143e-19`).
  - `pd_fixed_tuned(0.002)` vs `pd_base`: `+0.5260 pp` (`130/150`, `p = 4.075e-18`).
  - `horizon_sqrt` vs `pd_damped`: `+0.0923 pp` (`110/150`, `p = 1.517e-8`).
  - `horizon_sqrt` vs `pd_fixed_tuned`: **`+0.0103 pp` (`75/150`, `p = 0.9903` NS)** — confirmed tied overall.
- **Held-Out `WinoGrande T=600` (vs `EWMA-PM|pd_base`):**
  - `EWMA-PM|pd_damped = -0.0974 pp`, `EWMA-PM|horizon_sqrt = -0.0994 pp`, `EWMA-PM|anytime_decay = -0.0729 pp`, `EWMA-PM|pd_fixed_tuned = -0.2529 pp`. Confirmed: `horizon_sqrt` mitigates `0.002`'s sharp drop yet does NOT resolve the `T=600` shortfall vs `eta=0.02`.
- **`A1` Historical Tariffs (`n=24`):**
  - `TariffInformed|horizon_sqrt = +0.5472 pp` vs `EWMA-PM|horizon_sqrt = +0.4435 pp` (`+0.1036 pp`, `17/24`, `p = 8.463e-4`); `[ORACLE: TrueC-PD]|horizon_sqrt = +1.4862 pp` (`+0.9390 pp` above `TariffInformed`, `23/24`, `p = 3.576e-7`). Confirmed exact.
- **`TrainP99` Tight Budgets (`n=60`):** `EWMA-PM|horizon_sqrt+TrainP99` vs `EWMA-PM|horizon_sqrt` reduces `max_br` by `-0.0145` (`25/60` strict wins, `p = 1.611e-4`), while `Frontier_Tight` (`1.1217`) and `R2Bench_Tight` (`1.5792`) confirm Proposition 5.
- **Spend Confounding (`n=750` paired cells):** `horizon_sqrt` vs `pd_base`: Spearman $\rho = +0.0331$ (`p = 0.3653` NS); `pd_fixed_tuned` vs `pd_base`: $\rho = +0.0310$ (`p = 0.3965` NS). Zero spend confounding confirmed.

---

## 3. Independent Recomputation of Quality Tournament (`quality_tournament_{dev,eval}.csv`)

Recomputed directly from [quality_tournament_dev.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/quality_tournament_dev.csv) (`1,785` rows) and [quality_tournament_eval.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/quality_tournament_eval.csv) (`2,990` rows, `23` curves = `6` ID + `17` LODO):

- **Dev Leaderboard (`cal=none`, `7` curves):** `ExtraTreesRegressor` `+0.8875 pp`, `Pairwise-BTL-Logit` `+0.7787 pp`, `ExtraTreesClassifier` `+0.5285 pp`, `ElasticNet-Dense` `+0.1771 pp`, `Pairwise-Diff-Ridge` `+0.1011 pp`, `Ridge-Sparse-a30` `-0.0381 pp`. Exact match.
- **Eval Combined (`23` curves, Holm-adjusted vs `Ridge-Dense`):**
  - `ExtraTreesRegressor`: **`+1.3998 pp`** (`n=20`, `16/20` wins, `p = 5.8556e-4`, **`p_holm = 5.2700e-3`**; ID `+0.8027 pp`, LODO `+1.6557 pp`).
  - `Pairwise-BTL-Logit`: **`+1.3897 pp`** (`n=20`, `15/20` wins, `p = 1.2093e-3`, **`p_holm = 9.6741e-3`**; ID `+0.4556 pp`, LODO `+1.7901 pp`).
  - `ExtraTreesClassifier`: `+1.3651 pp` (`n=21`, `15/21` wins, `p = 1.1347e-2`, `p_holm = 7.9428e-2`; ID `+0.3535 pp`, LODO `+1.7698 pp`).
  - `HistGBR-Reg`: `-0.1523 pp` (`7/20`, `p_holm = 0.7145`); `Domain-Mean`: `-0.0847 pp` (`12/21`, `p_holm = 1.000`).
- **Calibration Ablation (`5` Core Predictors):**
  - ID (`is_ood=0`): `none` (`+0.2392 pp`, `ECE=0.0234`, `pair_inv=0.2713`) beats `intercept` (`+0.0684 pp`, `ECE=0.0252`), `platt` (`-0.0278 pp`, `ECE=0.0199`), and `isotonic` (`-0.2914 pp`, `ECE=0.0187`, `pair_inv=0.2801`).
  - LODO (`is_ood=1`): `isotonic` collapses to `-0.7255 pp` (`pair_inv=0.3551` vs `0.3308` for `none`).
- **Within-(Dataset, Fold, Regime) Demeaned Correlations (`n=207` non-NaN rows):**
  - `pair_inv_rate` correlates strongly (`r = -0.5682`, `p = 4.317e-19`; `-0.6067` when grouped by `[dataset, regime]` as reported in `quality_ranking_and_calibration_report.md`), whereas `MSE` (`r = -0.1280`, `p = 0.066` / `-0.0560`, `p = 0.471`), `LogLoss` (`r = +0.0009`, `p = 0.990`), and `ECE` (`r = -0.0719`, `p = 0.303`) are uncorrelated with routing Pareto quality. *(Audit note: slight `r` magnitude difference `-0.568` vs `-0.607` stems from `[dataset, fold, regime]` vs `[dataset, regime]` grouping on datasets with 2 LODO folds; both yield `p < 1e-17` for `pair_inv_rate` and NS for `MSE`/`LogLoss`/`ECE`.)*

---

## 4. Independent Recomputation of Probe Adaptation & Economics (`probe_adaptation_{dev,eval}.csv`)

Recomputed directly from [probe_adaptation_dev.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/probe_adaptation_dev.csv) (`3,680` rows) and [probe_adaptation_eval.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/probe_adaptation_eval.csv) (`11,640` rows):

- **Dev Tuning (`k* = 5.0`):** `Shrunk-Residual(k=5)` = `+2.2344 pp` vs `k=10` `+2.1988 pp`, `Unshrunk` `+2.0085 pp`, and `Direct-Probe-Mean` `+3.3544 pp` (disclosed head-to-head).
- **Eval Diagnostic Scaling (`n in {5, 10, 20, 30, 50}`):** `Shrunk(k*=5)` achieves `+1.4945 pp` (`n=5`), `+1.8465 pp` (`n=10`), `+2.5581 pp` (`n=20`), `+2.5914 pp` (`n=30`), `+2.9341 pp` (`n=50`). Exact match.
- **Sampling Ablation (`n=20`, matched `R=5` draws `draw < 5`, `n=36` clusters):**
  - `bal - sel_m = +0.9410 pp` (`23/36`, `p = 6.569e-3`, `p_holm = 2.506e-2`).
  - `bal - sel_n = +2.1928 pp` (`29/36`, `p = 3.360e-5`, `p_holm = 2.016e-4`).
  - `bal - topK = +2.2389 pp` (`26/36`, `p = 6.264e-3`, `p_holm = 2.506e-2`).
  - `bal - topK_m = +2.5318 pp` (`27/36`, `p = 3.843e-3`, `p_holm = 1.922e-2`).
  - `bal - u_ent = +0.2145 pp` (`p_holm = 0.5429` NS); `bal - u_margin = +0.2701 pp` (`p_holm = 0.7178` NS).
- **Trigger Ablation (`n=20`):** ID `z_ood_trigger` fires `5.5%` (`$0.0193`, `+0.0107 pp` vs unconditional `-$0.8637 pp`), OOD fires `58.0%` (`$1.3345`, `+1.3111 pp` vs `known_domain` `+2.6004 pp`).
- **Break-Even $T^*$ Reality Check (`n=20`, `Shrunk`, `40` clusters):**
  - `c_ann = $0.00`: `13/40` finite $T^*$ (`6/40 <= 1000`, `9/40 <= 3000`, `11/40 <= 10000`, median finite `T* = 1,494.7`).
  - `c_ann = $0.01`: `13/40` finite (`0/40 <= 1000`, `1/40 <= 3000`, `6/40 <= 10000`, median finite `T* = 10,072.3`).
  - `c_ann = $0.10`: `13/40` finite (`0/40 <= 3000`, `1/40 <= 10000`, median finite `T* = 95,243.0`).
  - `27/40` (`67.5%`) of clusters have $T^* = \infty$.

---

## 5. Independent Recomputation of 13-Test Causal Bottleneck (`causal_bottleneck_v4.csv`)

Recomputed directly from [causal_bottleneck_v4.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/causal_bottleneck_v4.csv) (`12,880` rows, `92` curves):

| Test ID | `n` | Recomputed Mean (`pp`) | Wins | `wilcoxon_p` | `p_holm` | Matches Report |
|---|---:|---:|---:|---:|---:|:---:|
| `H_A1_Ctrl_Damped_vs_OldCtrl_EWMA` | `92` | `+0.3594` | `66/92` | `1.248e-06` | `8.733e-06` | **Exact** |
| `H_A2_Ctrl_Horizon_vs_OldCtrl_EWMA` | `92` | `+0.4504` | `66/92` | `3.590e-08` | `3.590e-07` | **Exact** |
| `H_A3_Ctrl_Horizon_vs_Damped_EWMA_T300` | `46` | `+0.0522` | `25/46` | `1.330e-01` | `4.503e-01` | **Exact** |
| `H_B1_BestTrainQ_vs_OldQ_All` | `82` | `+1.6806` | `73/82` | `1.880e-12` | `2.256e-11` | **Exact** |
| `H_B2_BestTrainQ_vs_OldQ_LODO` | `46` | `+2.1612` | `39/46` | `5.162e-07` | `4.464e-06` | **Exact** |
| `H_B3_BestTrainQ_vs_OldQ_ID` | `36` | `+1.0664` | `34/36` | `4.960e-07` | `4.464e-06` | **Exact** |
| `H_C1_Probe20_Gross_vs_OldQ_LODO` | `48` | `+2.3940` | `27/48` | `5.274e-03` | `2.637e-02` | **Exact** |
| `H_C2_Probe20_Net000_vs_OldQ_LODO_T1000` | `22` | `+1.6435` | `9/22` | `5.446e-01` | `1.000e+00` | **Exact** |
| `H_C3_Probe20_Net001_vs_OldQ_LODO_T1000` | `5` | `+1.7598` | `1/5` | `6.250e-01` | `1.000e+00` | **Exact** |
| `H_D1_EWMA_vs_PD_On_BestTrainQ_Shock` | `36` | `+0.2082` | `23/36` | `1.126e-01` | `4.503e-01` | **Exact** |
| `H_D2_TrueC_vs_OldPredC_On_BestTrainQ` | `92` | `+1.0771` | `75/92` | `3.896e-11` | `4.286e-10` | **Exact** |
| `H_E1_EQProxy_vs_BestTrainQ_LODO_LeakGap` | `48` | `+1.8100` | `31/48` | `3.058e-04` | `1.835e-03` | **Exact** |
| `H_E2_TrueQOutcome_vs_EQProxy` | `88` | `+16.4722` | `88/88` | `3.731e-16` | `4.850e-15` | **Exact** |

*(All `max|diff| < 1e-12` against unrounded values.)*
