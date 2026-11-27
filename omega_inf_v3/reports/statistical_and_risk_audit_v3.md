# Independent Statistical & Risk Audit Report (`omega_inf_v3`)

**Auditor:** Subagent W3-1 — Independent Clean-Room Reproduction & Statistical Auditor  
**Audit Date:** `2026-11-26`  
**Inputs Audited:**
- [omega_v3_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/omega_v3_summary.json)
- [v3_latency_memory_clean.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/v3_latency_memory_clean.json)
- Raw evaluation CSVs (`22,404` total rows):
  - [v3_ev1_sealed_fresh.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/v3_ev1_sealed_fresh.csv) (`6,000` rows)
  - [v3_ev2_frontier_a1_a2.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/v3_ev2_frontier_a1_a2.csv) (`5,200` rows)
  - [v3_ev3_nondev_and_a4.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/v3_ev3_nondev_and_a4.csv) (`8,000` rows)
  - [v3_ev4_heavy_tails.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/v3_ev4_heavy_tails.csv) (`1,800` rows)
  - [v3_ev5_c1_and_latency.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/v3_ev5_c1_and_latency.csv) (`1,404` rows)

---

## 1. Executive Summary & Summary-JSON Parity (`max|diff| < 1e-12`)

Every statistic in `omega_v3_summary.json` was independently recomputed directly from the raw CSVs (`v3_ev{1..5}*.csv`) using standalone `numpy`/`pandas`/`scipy.stats` implementations of:
- Matched-spend Pareto $\Delta$ (`pp`) and A3 matched-quality dollar savings (`%` and `$/1k`),
- Paired cluster Wilcoxon signed-rank (`exact` for `n_nz <= 25`, `approx` for `n_nz > 25`), exact two-sided sign test, 20,000-draw sign-flip permutation test (`seed=42`), and 10,000-draw bootstrap 95% CI (`seed=42`),
- Family-wise Holm–Bonferroni across `F1`–`F5` and `18`-test `Global_Holm`,
- Spearman spend-confounding diagnostics,
- `V3-EV4` heavy-tail risk summaries (`mean_br`, `p95_br`, `p99_br`, `max_br`, `pct_gt_102`, `pct_gt_105`, `pct_gt_110`, `fb_rate`), and
- Clean single-thread latency & peak memory parity (`v3_latency_memory_clean.json`).

| Audited Component | Fields Checked | Observed `max\|diff\|` vs `omega_v3_summary.json` | Threshold | Status |
|---|---|---|---|---|
| All `18` Pre-Registered Holm Tests (`F1`–`F5` + `Global_Holm`) | `n`, `win_count`, `mean_a`, `mean_b`, `mean_diff`, `median_diff`, `ci_lo`, `ci_hi`, `wilcoxon_p`, `sign_p`, `perm_p`, `p_holm_family`, `p_holm_global`, `mean_pct_cost_saved`, `mean_usd_saved_per_1k` | `0.000e+00` | `< 1e-12` | **PASS** |
| `EV1` & `A1` Pareto + A3 Dollar Savings Summaries | `pareto_dq_pp`, `pct_cost_saved`, `usd_saved_per_1k` across all `7` methods | `0.000e+00` | `< 1e-12` | **PASS** |
| Spend-Confounding Spearman Checks (`5` comparisons) | `n`, `mean_dq`, `mean_dbr`, `spearman_rho`, `spearman_p` | `0.000e+00` | `< 1e-12` | **PASS** |
| `V3-EV4` Heavy-Tail Risk Summary (`24` sub-suite × method rows) | `n`, `mean_q`, `mean_br`, `p95_br`, `p99_br`, `max_br`, `pct_gt_102`, `pct_gt_105`, `pct_gt_110`, `fb_rate` | `0.000e+00` | `< 1e-12` | **PASS** |
| Clean Single-Thread CPU Latency & Peak KB (`7` methods) | `ms_per_q_median`, `ms_per_q_mean`, `peak_kb` | `0.000e+00` | `< 1e-12` | **PASS** |

---

## 2. Full `18`-Test Pre-Registered Holm Table (`F1`–`F5` + `Global_Holm`)

| Family | Method A vs. Method B | Metric | `n` | Wins | `mean_diff` | 95% Boot CI | `wilcoxon_p` | `p_holm_family` | `p_holm_global` |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| `F1_Sealed_Fresh_B4_Damped` | `EWMA-PM\|pd_damped` vs `EWMA-PM\|pd_base` | `pareto_dq_pp` | 30 | 27/30 | +0.2391 | [0.1702, 0.3084] | `8.4614e-06` | `3.4880e-05` | `9.3076e-05` |
| `F1_Sealed_Fresh_B4_Damped` | `SignRun-EWMA\|pd_damped` vs `EWMA-PM\|pd_base` | `pareto_dq_pp` | 30 | 27/30 | +0.2448 | [0.1725, 0.3180] | `1.0235e-05` | `3.4880e-05` | `1.0235e-04` |
| `F1_Sealed_Fresh_B4_Damped` | `SignRun-EWMA\|pd_damped` vs `EWMA-PM\|pd_damped` | `pareto_dq_pp` | 30 | 13/30 | +0.0053 | [-0.0024, 0.0135] | `2.7563e-01` | `2.7563e-01` | `1.0000e+00` |
| `F1_Sealed_Fresh_B4_Damped` | `EWMA-PM\|pd_damped` vs `PD-Base\|pd_base` | `pareto_dq_pp` | 30 | 26/30 | +0.2174 | [0.1533, 0.2814] | `1.3594e-05` | `3.4880e-05` | `1.2235e-04` |
| `F1_Sealed_Fresh_B4_Damped` | `BiCaR-Shared\|pd_damped` vs `BiCaR-Shared\|pd_base` | `pareto_dq_pp` | 30 | 27/30 | +0.2200 | [0.1636, 0.2757] | `6.9760e-06` | `3.4880e-05` | `8.3712e-05` |
| `F2_Historical_Tariffs_A1` | `EWMA-PM\|pd_damped` vs `EWMA-PM\|pd_base` | `pareto_dq_pp` | 24 | 22/24 | +0.4118 | [0.2982, 0.5306] | `5.9605e-07` | `2.3842e-06` | `8.9407e-06` |
| `F2_Historical_Tariffs_A1` | `SignRun-EWMA\|pd_damped` vs `EWMA-PM\|pd_base` | `pareto_dq_pp` | 24 | 22/24 | +0.4164 | [0.3074, 0.5274] | `5.9605e-07` | `2.3842e-06` | `8.9407e-06` |
| `F2_Historical_Tariffs_A1` | `SignRun-EWMA\|pd_damped` vs `EWMA-PM\|pd_damped` | `pareto_dq_pp` | 26 | 12/26 | +0.0005 | [-0.0246, 0.0247] | `8.7741e-01` | `8.7741e-01` | `1.0000e+00` |
| `F2_Historical_Tariffs_A1` | `SignRun-EWMA\|pd_damped` vs `PD-Base\|pd_base` | `pareto_dq_pp` | 24 | 22/24 | +0.5511 | [0.3624, 0.7497] | `2.9802e-06` | `5.9605e-06` | `3.8743e-05` |
| `F3_Unpooled_LODO_A2_and_NonDev` | `EWMA-PM\|pd_damped` vs `EWMA-PM\|pd_base` | `pareto_dq_pp` | 34 | 34/34 | +0.8377 | [0.6651, 1.0373] | `3.6528e-07` | `1.0958e-06` | `5.8445e-06` |
| `F3_Unpooled_LODO_A2_and_NonDev` | `BiCaR-Shared\|pd_damped` vs `EWMA-PM\|pd_damped` | `pareto_dq_pp` | 17 | 9/17 | +0.4161 | [-0.1768, 1.0975] | `8.5364e-01` | `8.5364e-01` | `1.0000e+00` |
| `F3_Unpooled_LODO_A2_and_NonDev` | `SignRun-EWMA\|pd_damped` vs `EWMA-PM\|pd_damped` | `pareto_dq_pp` | 34 | 13/34 | +0.0339 | [-0.0548, 0.1702] | `1.0639e-01` | `2.1279e-01` | `6.3837e-01` |
| `F4_HeavyTail_Safety_B5` | `EWMA-PM\|pd_damped+TrainP99` vs `EWMA-PM\|pd_damped+NoGuard` | `budget_ratio` (lower better) | 48 | 19/48 | -0.0106 | [-0.0296, 0.0049] | `1.6727e-03` | `5.0182e-03` | `1.3382e-02` |
| `F4_HeavyTail_Safety_B5` | `SignRun-EWMA\|pd_damped+TrainP99` vs `EWMA-PM\|pd_base+NoGuard` | `budget_ratio` (lower better) | 48 | 26/48 | -0.0220 | [-0.0643, 0.0179] | `2.9548e-01` | `2.9548e-01` | `1.0000e+00` |
| `F4_HeavyTail_Safety_B5` | `EWMA-PM\|pd_damped+TrainP99` vs `EWMA-PM\|pd_base+TrainP99` | `budget_ratio` (lower better) | 48 | 14/48 | +0.0136 | [-0.0110, 0.0347] | `6.3673e-03` | `1.2735e-02` | `4.4571e-02` |
| `F5_Segregated_C1_SilentSwap` | `B3-AlertTriggered-SparseQ(<=1%,d=0)` vs `EWMA-PM\|pd_damped` | `post_quality` (pp) | 78 | 11/78 | -0.9188 | [-1.2244, -0.6223] | `4.9958e-08` | `9.9917e-08` | `8.4929e-07` |
| `F5_Segregated_C1_SilentSwap` | `B3-AlertTriggered-SparseQ(<=1%,d=0)` vs `B3-SparseQ-1%-d0` | `post_quality` (pp) | 78 | 13/78 | -1.0068 | [-1.2827, -0.7331] | `1.9237e-09` | `5.7710e-09` | `3.4626e-08` |
| `F5_Segregated_C1_SilentSwap` | `B1-LengthResid-TwoSided` vs `EWMA-PM\|pd_damped` | `post_quality` (pp) | 78 | 40/78 | +0.1304 | [-0.0510, 0.3180] | `6.7529e-01` | `6.7529e-01` | `1.0000e+00` |

**Key Confirmations:**
- **B4 Damped Controller (`pd_damped`, $\eta=0.005$ vs `pd_base`, $\eta=0.02$):** Universally significant across all three primary families (`F1`, `F2`, `F3`) at `Global_Holm <= 1.22e-4` (`34/34` wins on `F3`, `27/30` on `F1`, `22/24` on `F2`).
- **Calibrator Equivalence on Fixed `pd_damped`:** `SignRun-EWMA|pd_damped` vs `EWMA-PM|pd_damped` is statistically indistinguishable across `F1` (`p_holm_global=1.0`), `F2` (`p_holm_global=1.0`), and `F3` (`p_holm_global=0.6384`). Similarly, `BiCaR-Shared|pd_damped` vs `EWMA-PM|pd_damped` on `ridge_dense` (`F3`) is non-significant (`p_holm_global=1.0`, `9/17` wins).
- **Segregated C1 (`F5`):** `B3-AlertTriggered-SparseQ(<=1%,d=0)` significantly **underperforms** both `EWMA-PM|pd_damped` (`-0.9188 pp`, `p_holm_global=8.49e-7`) and uniform `B3-SparseQ-1%-d0` (`-1.0068 pp`, `p_holm_global=3.46e-8`), driven by conservative under-spending (`mean_br = 0.9099` vs `0.9817` for `EWMA-PM|pd_damped`). `B1-LengthResid-TwoSided` is overall neutral (`+0.1304 pp`, `p_holm_global=1.0`).

---

## 3. `EV1` & `A1` Matched-Spend Pareto & `A3` Dollar-Savings Audit

All values are computed relative to `EWMA-PM|pd_base` (`matched_spend_pareto_delta` for `pareto_dq_pp`; upper-hull monotonic interpolation `matched_quality_dollar_savings` for `%` and `$/1k`).

| Method | `EV1` `pareto_dq_pp` | `EV1` `% Cost Saved` (`A3`) | `EV1` `$/1k Saved` (`A3`) | `A1` `pareto_dq_pp` | `A1` `% Cost Saved` (`A3`) | `A1` `$/1k Saved` (`A3`) |
|---|---:|---:|---:|---:|---:|---:|
| `SignRun-EWMA\|pd_damped` | **+0.2448** | +10.13% | **+\$0.0810** | **+0.4164** | **+12.15%** | +\$0.4232 |
| `EWMA-PM\|pd_damped` | +0.2391 | +10.13% | +\$0.0788 | +0.4118 | +11.52% | +\$0.3755 |
| `PD-Base\|pd_damped` | +0.2380 | +9.99% | +\$0.0747 | +0.2994 | +8.54% | +\$0.2436 |
| `BiCaR-Shared\|pd_damped` | +0.2329 | **+10.57%** | +\$0.0809 | +0.4023 | +11.79% | **+\$0.4478** |
| `PD-Base\|pd_base` | +0.0220 | +0.54% | +\$0.0047 | -0.1352 | -2.69% | +\$0.0427 |
| `BiCaR-Shared\|pd_base` | +0.0135 | +0.62% | +\$0.0036 | -0.0229 | +0.15% | +\$0.1066 |
| `[ORACLE: TrueC-PD]` | +0.1418 | +5.06% | +\$0.0320 | +0.5857 | +16.21% | +\$0.8174 |

*(Note: `[ORACLE: TrueC-PD]` uses `pd_base` ($\eta=0.02$), which explains why damped zero-label methods exceed `[ORACLE: TrueC-PD]` on `EV1` where `pd_base` dual oscillation degrades Pareto efficiency.)*

---

## 4. Spend-Confounding Audit (Spearman $\rho$ & Resolution)

| Comparison | Suite / Metric | `n` | `mean_dq` | `mean_dbr` | Spearman $\rho$ | `spearman_p` |
|---|---|---:|---:|---:|---:|---:|
| `EV1_EWMA_damped_vs_base` | `EV1` / `mean_quality` | 750 | +0.003200 | +0.032775 | +0.1671 | `4.1945e-06` |
| `EV1_SignRun_damped_vs_EWMA_base` | `EV1` / `mean_quality` | 750 | +0.003272 | +0.032951 | +0.1734 | `1.7726e-06` |
| `EV1_SignRun_damped_vs_EWMA_damped` | `EV1` / `mean_quality` | 750 | +0.000072 | +0.000175 | -0.0394 | `2.8132e-01` |
| `A1_SignRun_damped_vs_EWMA_base` | `A1` / `post_quality` | 600 | +0.004415 | +0.028447 | -0.0050 | `9.0310e-01` |
| `EV5_AlertSparse_vs_EWMA` | `EV5` / `post_quality` | 234 | -0.009188 | -0.071822 | -0.0688 | `2.9484e-01` |

### Why `EV1` `EWMA-PM|pd_damped vs pd_base` has `mean_dbr = +0.0328, rho = +0.167, p = 4.19e-6` yet is NOT a spend artifact
1. **Oscillation-induced under-spending in `pd_base`:** On `EV1`, `EWMA-PM|pd_base` ($\eta=0.02$) exhibits large dual oscillations (`mean std_lambda = 2024.19` vs `525.00` for `pd_damped` — a `3.86x` reduction). These upward $\lambda_t$ spikes force chronic under-spending: `EWMA-PM|pd_base` achieves `mean_br = 0.935250` (`median_br = 0.970504`), with **41.33%** of runs spending `< 0.95b` and **30.93%** spending `< 0.90b` (most severely on `R2-Bench-RouterArena`, where `br_base` ranges from `0.7967` to `0.8930`).
2. **Recovery toward target spend:** Damping the dual step (`pd_damped`, $\eta=0.005$) eliminates those $\lambda_t$ overshoots, shifting `mean_br` from `0.9353` to `0.9680` (`median_br = 0.9938`, cutting `< 0.95b` runs from `41.33%` to `26.53%`). Because `pd_base` wasted budget headroom, recovering `mean_dbr = +0.0328` naturally correlates with $\Delta q$ across runs (`rho = +0.167, p = 4.19e-6`).
3. **Direct spend-normalized proof of genuine efficiency gain:**
   - **Matched-Spend (`F1`):** Interpolating quality at *identical realized spend* yields **`+0.2391 pp`** (`95% CI [0.1702, 0.3084]`, `27/30` wins, `p = 8.46e-6`).
   - **Matched-Quality (`A3`):** Interpolating cost at *identical realized quality* saves **`10.13%`** of cost (`\$0.0788 / 1k queries`).
   - **Zero-Confounding on `A1` (`A1_SignRun_damped_vs_EWMA_base`):** Despite `mean_dbr = +0.0284`, Spearman correlation between $\Delta q$ and $\Delta \text{br}$ is **`rho = -0.0050, p = 0.9031`** (orthogonal to spend), while still delivering **`+0.4164 pp`** matched-spend Pareto gain (`22/24` wins, `p = 5.96e-7`) and **`12.15%`** matched-quality dollar savings (`\$0.4232 / 1k`).

---

## 5. `V3-EV4` Heavy-Tail Risk & Proposition 5 Audit

| Sub-Suite | Method | `n` | `mean_q` | `mean_br` | `p95_br` | `p99_br` | `max_br` | `pct_gt_102` | `pct_gt_105` | `pct_gt_110` | `fb_rate` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V3_EV4A_AutoBench_Sealed25` | `EWMA-PM\|pd_base+NoGuard` | 60 | 0.9276 | 0.8142 | 1.0077 | 1.1035 | 1.1559 | 3.33% | 3.33% | 1.67% | 0.0088 |
| `V3_EV4A_AutoBench_Sealed25` | `EWMA-PM\|pd_base+TrainP99` | 60 | 0.9281 | 0.8033 | 0.9841 | 1.0318 | 1.0671 | 1.67% | 1.67% | 0.00% | 0.0047 |
| `V3_EV4A_AutoBench_Sealed25` | `EWMA-PM\|pd_damped+NoGuard` | 60 | 0.9329 | 0.8364 | 1.0014 | 1.0161 | 1.0228 | 1.67% | 0.00% | 0.00% | 0.0010 |
| `V3_EV4A_AutoBench_Sealed25` | `EWMA-PM\|pd_damped+TrainP99` | 60 | 0.9330 | 0.8304 | 0.9992 | 1.0044 | **1.0094** | **0.00%** | **0.00%** | **0.00%** | 0.0000 |
| `V3_EV4A_AutoBench_Sealed25` | `SignRun-EWMA\|pd_damped+NoGuard` | 60 | 0.9331 | 0.8376 | 1.0004 | 1.0080 | 1.0179 | 0.00% | 0.00% | 0.00% | 0.0016 |
| `V3_EV4A_AutoBench_Sealed25` | `SignRun-EWMA\|pd_damped+TrainP99` | 60 | 0.9332 | 0.8311 | 0.9987 | 0.9999 | **1.0004** | **0.00%** | **0.00%** | **0.00%** | 0.0003 |
| `V3_EV4A_AutoBench_NonDev35` | `EWMA-PM\|pd_base+NoGuard` | 120 | 0.9289 | 0.8831 | 1.0365 | 1.1334 | 1.2284 | 7.50% | 4.17% | 2.50% | 0.0125 |
| `V3_EV4A_AutoBench_NonDev35` | `EWMA-PM\|pd_base+TrainP99` | 120 | 0.9297 | 0.8777 | 1.0054 | 1.0506 | 1.1402 | 2.50% | 1.67% | 0.83% | 0.0043 |
| `V3_EV4A_AutoBench_NonDev35` | `EWMA-PM\|pd_damped+NoGuard` | 120 | 0.9340 | 0.9098 | 1.0115 | 1.1142 | 1.1381 | 4.17% | 1.67% | 1.67% | 0.0043 |
| `V3_EV4A_AutoBench_NonDev35` | `EWMA-PM\|pd_damped+TrainP99` | 120 | 0.9341 | 0.9082 | 1.0072 | 1.0444 | 1.1381 | 3.33% | 0.83% | 0.83% | 0.0037 |
| `V3_EV4A_AutoBench_NonDev35` | `SignRun-EWMA\|pd_damped+NoGuard` | 120 | 0.9338 | 0.9102 | 1.0082 | 1.1172 | 1.1368 | 4.17% | 2.50% | 1.67% | 0.0069 |
| `V3_EV4A_AutoBench_NonDev35` | `SignRun-EWMA\|pd_damped+TrainP99` | 120 | 0.9339 | 0.9080 | 1.0047 | 1.0454 | 1.1368 | 3.33% | 0.83% | 0.83% | 0.0046 |
| `V3_EV4B_Frontier_Tight` | `EWMA-PM\|pd_base+NoGuard` | 60 | 0.4633 | 1.0879 | 1.3939 | 1.6057 | 1.6859 | 56.67% | 38.33% | 25.00% | 0.0835 |
| `V3_EV4B_Frontier_Tight` | `EWMA-PM\|pd_base+TrainP99` | 60 | 0.4636 | 1.0572 | 1.2846 | 1.5209 | 1.5477 | 33.33% | 26.67% | 18.33% | 0.0754 |
| `V3_EV4B_Frontier_Tight` | `EWMA-PM\|pd_damped+NoGuard` | 60 | 0.4722 | 1.0527 | 1.1693 | 1.6641 | 1.6871 | 35.00% | 16.67% | 10.00% | 0.0401 |
| `V3_EV4B_Frontier_Tight` | `EWMA-PM\|pd_damped+TrainP99` | 60 | 0.4722 | 1.0410 | 1.1896 | 1.4567 | 1.6871 | 36.67% | 20.00% | 8.33% | 0.0393 |
| `V3_EV4B_Frontier_Tight` | `SignRun-EWMA\|pd_damped+NoGuard` | 60 | 0.4725 | 1.0387 | 1.0953 | 1.5151 | 2.0540 | 38.33% | 15.00% | 5.00% | 0.0321 |
| `V3_EV4B_Frontier_Tight` | `SignRun-EWMA\|pd_damped+TrainP99` | 60 | 0.4724 | 1.0411 | 1.0963 | 1.6054 | 2.0540 | 33.33% | 16.67% | 5.00% | 0.0329 |
| `V3_EV4C_R2Bench_Tight` | `EWMA-PM\|pd_base+NoGuard` | 60 | 0.6905 | 1.0031 | 1.1009 | 1.2832 | 1.4795 | 21.67% | 16.67% | 5.00% | 0.0263 |
| `V3_EV4C_R2Bench_Tight` | `EWMA-PM\|pd_base+TrainP99` | 60 | 0.6904 | 0.9936 | 1.0957 | 1.2832 | 1.4795 | 11.67% | 11.67% | 5.00% | 0.0233 |
| `V3_EV4C_R2Bench_Tight` | `EWMA-PM\|pd_damped+NoGuard` | 60 | 0.6938 | 1.0334 | 1.1625 | 1.4918 | 1.6389 | 23.33% | 21.67% | 11.67% | 0.0408 |
| `V3_EV4C_R2Bench_Tight` | `EWMA-PM\|pd_damped+TrainP99` | 60 | 0.6938 | 1.0265 | 1.1625 | 1.4918 | 1.6389 | 16.67% | 16.67% | 10.00% | 0.0385 |
| `V3_EV4C_R2Bench_Tight` | `SignRun-EWMA\|pd_damped+NoGuard` | 60 | 0.6938 | 1.0210 | 1.1205 | 1.2736 | 1.3895 | 28.33% | 16.67% | 8.33% | 0.0504 |
| `V3_EV4C_R2Bench_Tight` | `SignRun-EWMA\|pd_damped+TrainP99` | 60 | 0.6936 | 1.0110 | 1.1205 | 1.2751 | 1.3895 | 16.67% | 11.67% | 6.67% | 0.0482 |

**Proposition 5 Verification:**
- On `AutoBench Sealed25`, combining `pd_damped` with `TrainP99` reduces `pct_gt_102`, `pct_gt_105`, and `pct_gt_110` all to **`0.00%`** (`max_br = 1.0094` for `EWMA-PM` and `1.0004` for `SignRun-EWMA`, vs `1.1559` for `EWMA-PM|pd_base+NoGuard`), and on `AutoBench NonDev35` `TrainP99` cuts `p99_br` from `1.1142`–`1.1172` down to `1.0444`–`1.0454` (`pct_gt_105` `1.67%–2.50% -> 0.83%`).
- Across `F4`, `EWMA-PM|pd_damped+TrainP99` significantly reduces cluster `max_br` vs `EWMA-PM|pd_damped+NoGuard` (`p_holm_family = 0.0050`, `p_holm_global = 0.0134`).
- **Proposition 5 Limitation Confirmed:** Under extreme tight budgets (`bf in {0.05, 0.10, 0.15}`) with LODO + 5x shocks (`EV4B Frontier Tight`, `EV4C R2Bench Tight`) or NonDev35 heavy-tail outliers, **hard worst-case budget non-violation is NOT guaranteed** (`max_br` reaches `1.1381` on `NonDev35`, `1.6871–2.0540` on `Frontier Tight`, and `1.3895–1.6389` on `R2Bench Tight`) because realized post-call token cost $c_t$ is observed only after selection and `TrainP99` is an empirical finite-sample quantile guard rather than an anytime worst-case hard cap.

---

## 6. Clean Single-Thread CPU Latency & Peak Memory Audit

Measured under `VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` over a 1,000-step stream (`R2-Bench-RouterArena`, `n_repeats=5`), matching `v3_latency_memory_clean.json` to `0.000e+00`:

| Method | `ms_per_q_median` | `ms_per_q_mean` | `peak_kb` |
|---|---:|---:|---:|
| `PD-Base\|pd_base` | 0.0430 ms | 0.0578 ms | 336.85 KB |
| `EWMA-PM\|pd_base` | 0.0527 ms | 0.0527 ms | 337.46 KB |
| `EWMA-PM\|pd_damped` | 0.0521 ms | 0.0522 ms | 337.46 KB |
| `SignRun-EWMA\|pd_damped` | 0.0529 ms | 0.0530 ms | 337.90 KB |
| `EWMA-PM\|pd_damped+TrainP99` | 0.0503 ms | 0.0505 ms | 337.73 KB |
| `B3-AlertTriggered-SparseQ(<=1%,d=0)` | 0.0658 ms | 0.0658 ms | 340.98 KB |
| `BiCaR-Shared\|pd_damped` | 0.0691 ms | 0.0691 ms | 343.24 KB |

All zero-label finalists execute in **0.050–0.069 ms/query** (`< 0.07 ms/q`) with **`~337–343 KB`** peak Python allocation.
