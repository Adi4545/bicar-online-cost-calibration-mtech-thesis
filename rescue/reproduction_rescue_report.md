# Clean-Room Independent Verification Report — BiCaR Scientific Rescue

**Agent:** Specialist Subagent R05 (Clean-Room Rescue Reproducer)  
**Target Workspace:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/`  
**Execution Environment:** Fresh single-threaded Python 3.11.5 processes (`VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`)  
**Isolation Guarantee:** All reproduction outputs written exclusively inside [`rescue/repro_run/`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue/repro_run/); zero mutations to [`rescue/results/`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue/results/), `src/`, or sibling workspaces.

---

## 1. Dataset Integrity & Unit Test Verification

### 1.1 SHA-256 Dataset Artifact Check (`data/acquisition/download_verify.py --verify-only`)
**Result:** **8 / 8 VERIFIED** (`ALL 8/8 DATASET ARTIFACTS VERIFIED.`)

| Artifact | Status | SHA-256 Prefix | Size (bytes) |
| :--- | :---: | :--- | ---: |
| `sprout_o3mini` | VERIFIED | `feae58fba399427e...` | 25,268,225 |
| `routerbench_0shot` | VERIFIED | `7e9a4557ac552715...` | 12,400,811 |
| `routerbench_5shot` | VERIFIED | `1af3b5c8d890d9d6...` | 19,680,595 |
| `autobench_answers` | VERIFIED | `4a588e9f7d78847a...` | 756,122 |
| `autobench_decisions` | VERIFIED | `fa930effbc2bf868...` | 82,072 |
| `autobench_questions` | VERIFIED | `c09fff8818218333...` | 298,329 |
| `autobench_matrix` | VERIFIED | `a3e6b4891c67c322...` | 446,326 |
| `fusionbench` | VERIFIED | `268d666fdf796b0d...` | 2,849,221 |

### 1.2 Automated Test Suite (`pytest -v tests/`)
**Result:** **13 / 13 PASSED** in `4.00s` (`tests/test_ospr_suite.py`: 8 passed; `tests/test_rescue_baselines.py`: 5 passed).

---

## 2. Clean-Room Reproduction Across All 4 Benchmarks (6,945 Rows)

**Runner Script:** [`rescue/repro_run/reproduce_rescue.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue/repro_run/reproduce_rescue.py)  
**Machine-Readable Diff Summary:** [`rescue/repro_run/repro_diff_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue/repro_run/repro_diff_summary.json)

The clean-room runner imported directly from `src/` and [`rescue/run_rescue_experiments.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue/run_rescue_experiments.py) (patching `OUT_DIR` in-process to `rescue/repro_run/`), executing:
- **Suite 2 (`run_suite2_price_drift`):** 2,385 rows (`SPROUT-o3mini` real token-table counterfactuals + `SPROUT-o3mini` & `RouterBench-0shot` bill drift)
- **Suite 3B (`run_suite3b_fusionbench_shocks`):** 1,620 rows (`FusionBench` 20-LLM prospective uniform/asymmetric/cut price shocks)
- **Suite 4A (`run_suite4a_autobench_contextual`):** 2,240 rows (`AutoBench-2026-10` contextual 5-split Ridge & HistGBR shocks)
- **Suite 5 (`run_suite5_pareto_and_latency`):** 700 Pareto rows (`SPROUT-o3mini`, `RouterBench-0shot`, `FusionBench`) + single-thread CPU latency benchmark

### 2.1 File-Level SHA-256 & Row Parity

| Saved Reference File (`rescue/results/`) | Rows | Exact SHA-256 (Both Reference & Clean-Room Copy) | Row Order Identical | Global `max\|diff\|` |
| :--- | ---: | :--- | :---: | ---: |
| [`rescue_suite2_price_drift.csv`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue/results/rescue_suite2_price_drift.csv) | 2,385 | `901cd14d35652892280628c88bb222eab1342157d3348d9ecb678b8d91c4458e` | `True` | `0.000e+00` |
| [`rescue_suite3_fusionbench_shocks.csv`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue/results/rescue_suite3_fusionbench_shocks.csv) | 1,620 | `9f19ed9b3ece8ca122abdef080e556a8f88289003370a0012f5afc195ff0d64e` | `True` | `0.000e+00` |
| [`rescue_suite4a_autobench_contextual.csv`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue/results/rescue_suite4a_autobench_contextual.csv) | 2,240 | `295a4aca696db45fc76c34b2a4249bf8de2c7cc8189566073ce30739f6395ab1` | `True` | `0.000e+00` |
| [`rescue_suite5_pareto.csv`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue/results/rescue_suite5_pareto.csv) | 700 | `252fba67e764ba42b9beeb49e68479a8ccd7f6be3501e89a9338ef6d5e7845ea` | `True` | `0.000e+00` |
| **Total Reproduced** | **6,945** | **All 4 CSV files byte-for-byte identical** | **`True`** | **`0.000e+00`** |

### 2.2 Cell-by-Cell Numeric Column Parity (`max|diff|`)

Every numeric column—including all 7 target columns (`mean_quality`, `post_quality`, `mean_cost`, `budget_ratio`, `log_cost_mae_cal`, `max_w_sh_norm`, `max_w_m_norm`) and all auxiliary numeric columns (`id_quality`, `ood_quality`, `id_cost`, `ood_cost`, `target_b`, `hard_cap_fallback_rate`, `log_cost_mae_raw`, `pre_quality`)—matched with exact NaN-mask equality and `max|diff| = 0.000e+00`:

| Numeric Column | Suite 2 (`n_valid`) | Suite 3B (`n_valid`) | Suite 4A (`n_valid`) | Suite 5 Pareto (`n_valid`) | Exact `max\|diff\|` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `mean_quality` | 2,385 | 1,620 | 2,240 | 700 | **`0.000e+00`** |
| `post_quality` | 2,385 | 1,620 | 2,240 | — *(not in S5)* | **`0.000e+00`** |
| `mean_cost` | 2,385 | 1,620 | 2,240 | 700 | **`0.000e+00`** |
| `budget_ratio` | 2,385 | 1,620 | 2,240 | 700 | **`0.000e+00`** |
| `log_cost_mae_cal` | 1,755 | 1,260 | 1,600 | 420 | **`0.000e+00`** |
| `max_w_sh_norm` | 1,755 | 1,260 | 1,600 | 420 | **`0.000e+00`** |
| `max_w_m_norm` | 1,125 | 900 | 960 | 280 | **`0.000e+00`** |
| All other numeric cols (`id_*`, `ood_*`, `target_b`, `fallback`, `mae_raw`, `pre_quality`) | 1,755–2,385 | 1,260–1,620 | 1,600–2,240 | 420–700 | **`0.000e+00`** |

### 2.3 Suite 5 Single-Thread CPU Latency Sanity Check (`ms/query`)

| Metric | Saved [`rescue_suite5_latency.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue/results/rescue_suite5_latency.json) | Clean-Room [`rescue/repro_run/rescue_suite5_latency.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue/repro_run/rescue_suite5_latency.json) |
| :--- | ---: | ---: |
| `featurizer_single_query_ms` | 1.5385 | 1.6207 |
| `ridge_predictor_single_query_ms` | 0.0925 | 0.0957 |
| `hgb_predictor_single_query_ms` | 18.1973 | 19.4905 |
| `pd_base_step_ms` | 0.02195 | 0.02411 |
| `ewma_pm_step_ms` | 0.04451 | 0.05021 |
| `bicar_shared_step_ms` | 0.06302 | 0.06810 |
| `bicar_hier_step_ms` | 0.07455 | 0.08464 |
| `bicar_hier_clip_step_ms` | 0.10162 | 0.11741 |

---

## 3. Theorem 3 Part 1C Full-Rank `T=5000` (`3500→1500`) Deterministic Seed-0 Parity

Verified against [`rescue/test_rls_failure_regime.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue/test_rls_failure_regime.py) and `src.routing.bicar.run_bicar_policy`:

- **Standard Fold Bit-Identity (`verify_bit_identity(fold_ce)`):** `max_abs_diff = 0.000e+00` across all 5 modes.
- **Full-Rank Feature Matrix (`col 2` `newline_count==0` dropped):** shape `(7922, 18)`, `min_singular_value = 8.557956`.
- **Seed-0 (`3500` pure-ASCII English ID → `1500` Chinese-Eval OOD, `T=5000`, `pm_cols=(2,)`) Parity:**

| Method | `src` vs `instrumented` `max\|diff\|` | Deterministic Repeat `max\|diff\|` | `mean_quality` | `ood_quality` | `max_w_sh_norm` | `max_eig(P_sh)` | `min_eig(P_sh)` | `n_exp_overflow` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PD-Base` | **`0.000e+00`** | **`0.000e+00`** | 0.637160 | 0.360833 | 0.0000 | `3.33e-02` | `+3.33e-02` | 0 |
| `BiCaR-Hier(clip)` | **`0.000e+00`** | **`0.000e+00`** | **0.643810** | **0.386333** | **0.3927** | **`3.33e-02`** | **`+3.33e-02`** | **0** |
| `UnbRLS(clip)` | **`0.000e+00`** | **`0.000e+00`** | 0.634860 | 0.354667 | `1.16e+03` | `4.05e+11` | **`-1.72e+03`** | 0 |

- **5-Seed Part 1C Aggregate Confirmation (`T=5000`, `VECLIB_MAXIMUM_THREADS=1`):** `BiCaR-Hier(clip)` achieves `mean_q = 0.6465` (`ood_q = 0.3853`, `log_mae_cal_ood = 0.2649`, worst `||w_sh||_2 = 0.4516`, `0` overflows) and `BiCaR-ClipRes` achieves `mean_q = 0.6464` (`ood_q = 0.3853`, `log_mae_cal_ood = 0.2648`, worst `||w_sh||_2 = 0.4512`), whereas `UnbRLS(clip)` suffers IEEE-754 covariance breakdown (`max_eig(P_sh) = 4.05e+11`, `min_eig(P_sh) = -5.89e+03 < 0`, worst `||w_sh||_2 = 1.30e+07`, `ood_q = 0.3743`) and `UnbRLS(unclip)` suffers `14` `exp` overflows (`ood_q = 0.3501`, `log_mae_cal_ood = 3.9485`).
