# Independent Verification & Reproduction Audit Report — Project Omega Infinity (Path B)

**Role:** Independent Verification & Reproduction Auditor (Division F, Agents 39, 40, 42, 43, 44)  
**Workspace:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute`  
**Audit Date:** 2026-11-26  
**Overall Verdict:** **PASS (Integrity, Firewall, Statistical Parity, Tests, and Clean-Room Reproduction Verified)**

---

## 1. Repository Isolation & Git Integrity (`git status` / `git diff main`)

- **Branch & Commit Lineage:**
  - Active branch: `path-b-research`
  - Pre-evaluation lock commit (`HEAD`): `7991bbe` (`Path B: record pre-evaluation git lock SHA`)
  - Core Path B commit: `3b263a2` (`Path B: frozen protocol, core modules, firewall tests, fresh datasets, and dev tournament`)
  - Upstream `main` / `origin/main` commit: `5486719` (`Finalize Project Omega Absolute Inf (Option 2): verified Diag 1-7, Wave 2 remediations, 0-leak PDFs, and final audit`)
- **Zero Modification Outside `path_b/`:**
  - Executed `git diff --name-only main -- ':!path_b/'` — returned **empty output (0 files)**.
  - Executed `git diff main --stat` — all **21 tracked changed files** (4,514 insertions) reside strictly inside `path_b/`.
  - Executed `git status` — all untracked post-lock artifacts (`analyze_path_b.py`, `reproduce_path_b.py`, `reports/`, `results/`) reside strictly inside `path_b/`.

---

## 2. Pre-Evaluation Protocol Lock SHA-256 Verification

Verified all **9** SHA-256 digests in [frozen_protocol_lock.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/config/frozen_protocol_lock.json) (`locked_at`: `2026-11-26T22:53:55+05:30`, `pre_eval_git_commit`: `3b263a2f5c1d85a4be4972d34e38d90f96c445e4`) against the current files on disk:

| Locked File | Expected SHA-256 (prefix) | Current SHA-256 (prefix) | Status |
|---|---|---|---|
| [frozen_protocol.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/config/frozen_protocol.json) | `a3eb85e1576f44c9...` | `a3eb85e1576f44c9...` | **MATCH** |
| [run_final_evaluation.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/experiments/run_final_evaluation.py) | `67bc4485fd7669e8...` | `67bc4485fd7669e8...` | **MATCH** |
| [aggregation.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/aggregation.py) | `a05adb73a6af4e1d...` | `a05adb73a6af4e1d...` | **MATCH** |
| [experts.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/experts.py) | `94912de5fa599041...` | `94912de5fa599041...` | **MATCH** |
| [exploration.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/exploration.py) | `f03e9f6e187ae45b...` | `f03e9f6e187ae45b...` | **MATCH** |
| [fresh_loaders.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/fresh_loaders.py) | `662d8f0fd9596c5a...` | `662d8f0fd9596c5a...` | **MATCH** |
| [router.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/router.py) | `453ffcc27dc10bc1...` | `453ffcc27dc10bc1...` | **MATCH** |
| [stats.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/stats.py) | `b6e3c265828d5309...` | `b6e3c265828d5309...` | **MATCH** |
| [test_path_b.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/tests/test_path_b.py) | `51091149da9d82f6...` | `51091149da9d82f6...` | **MATCH** |

**Result:** **9/9 MATCH (`ALL_CHECKSUMS_MATCH: True`)**. Zero post-lock tampering detected.

---

## 3. Line-by-Line Source Audit (`path_b/src/*.py`)

Audited every module in `path_b/src/`: [experts.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/experts.py), [aggregation.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/aggregation.py), [exploration.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/exploration.py), [router.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/router.py), [stats.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/stats.py), and [fresh_loaders.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/fresh_loaders.py).

### 3.1 Strict Online Feedback Firewall
- **No `Q_true` leakage:** In [router.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/router.py#L181-L266), `Q_true_arr` is accessed **only** after arm selection `m_t` at line 224 (`q_t = float(Q_true_arr[t, m_t])`) for realized quality logging (`q_real[t]`) and line 233 (`q_greedy_true=float(Q_true_arr[t, greedy_m])`) passed into `explorer.record_outcome(...)` strictly to accumulate `probe_q_delta_sum` (a post-hoc reporting counter never read back by `maybe_probe` or any policy state).
- **No unselected-arm cost leakage (`C_true[t, m != m_t]`):** `C_true_arr` is indexed only at `[t, m_t]` at line 223 (`c_t = float(C_true_arr[t, m_t])`). Neither `experts`, `agg`, `explorer`, nor `_step_pacer` ever receives `C_true_arr[t, m]` for `m != m_t`.
- **No future leakage (`C_true[s > t]`):** The online loop processes `t = 0 .. T-1` sequentially; `Psi[t]` depends only on `X_ctx[t]`, and all state updates (`agg.update`, `exp.update`, `_step_pacer`) depend only on `(t, m_t, psi, c_t)`.
- **Empirically confirmed by unit test:** `test_zero_online_label_and_counterfactual_cost_leakage` in [test_path_b.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/tests/test_path_b.py#L86-L146) verifies bit-identical decisions, weights, and `lam_trace` under randomized `Q_true`, corrupted unselected `C_true[t, m != m_t]`, and `10x` perturbed future `C_true[t0:]`.

### 3.2 Pre-Selection Expert Evaluation
- In [router.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/router.py#L181-L183), **strictly before** arm selection (`m_t`), all experts predict `expert_deltas = np.vstack([exp.predict_log_corr(psi) for exp in experts])` and [aggregation.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/aggregation.py#L72-L98) computes both the mixture prediction `c_eff` and the pre-selection per-expert cost predictions `expert_c_preds = c_hat_row[None, :] * np.exp(clipped_deltas)`.
- Post-selection ([router.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/router.py#L247)), `agg.update(m_t=m_t, c_t=c_t, expert_c_preds=expert_c_preds)` scores every expert `k` solely against `expert_c_preds[k, m_t]` (the prediction made **before** seeing `c_t`) via `losses = np.minimum(np.abs(np.log(c_safe / preds_m)), self.clip_loss)`.
- *Minor implementation note:* On forced fallback steps (`forced_fb[t] = True`, [router.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/router.py#L186-L190)), `c_eff_chosen` is logged as raw `C_hat_arr[t, cheapest_idx]` (preserving exact bit-for-bit parity with `src/routing/bicar.py:171` and `src/routing/baselines.py:193`), while `agg.update` and `exp.update` still run normally using `expert_c_preds` and `y_r`.

### 3.3 Independent Expert Updates (Zero Gauss-Seidel Coupling)
- In [router.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/router.py#L248-L249), each expert receives the exact same clipped receipt log-residual `y_r` (`for exp in experts: exp.update(m_t=m_t, psi=psi, y_r=y_r, t=t)`).
- Inspection of [experts.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/experts.py#L44-L166) confirms `EwmaPmExpert`, `BiCaRSharedExpert`, `EfraSharedExpert`, and `IdentityExpert` share zero mutable state and subtract zero cross-expert residuals.
- Confirmed by `test_expert_state_independence` ([test_path_b.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/tests/test_path_b.py#L149-L172)), matching standalone expert trajectories to `< 1e-12`.

### 3.4 Exploration Cost Accounting & Honest Budget-Safety Semantics
- **Cost accounting:** [exploration.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/exploration.py#L163-L171) and [router.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/router.py#L291-L295) log `n_probes`, `probe_cost_usd` (sum of realized `c_t` on `is_probe` steps), `probe_cost_frac_B` (`probe_cost_usd / (target_b * T)`), and `probe_q_loss_avg` (`-probe_q_delta_sum / n_probes`).
- **Interpretation note on `probe_q_loss_avg`:** Because `budget_aware_stale` enforces `q_hat[m] - q_hat[greedy_m] > min_q_upside` (`0.03`), probed arms typically have higher quality than `greedy_m`, yielding **negative** mean `probe_q_loss_avg` across suites (`-0.0137` to `-0.0969`, i.e., a quality *gain* on probed queries paid for by higher per-probe dollar cost).
- **Honest budget-safety semantics:**
  - The module docstring of [exploration.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/exploration.py#L3-L7) explicitly disclaims almost-sure hard-budget guarantees, stating it provides *budget-aware / risk-controlled* exploration because ex-ante checks rely on predicted `c_eff` before heavy-tailed post-call billing `c_t` is revealed.
  - [router.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/router.py#L87) renames the reserve check parameter honestly to `enforce_reserve_guard` (while keeping the output key `"hard_cap_fallback_rate"` strictly for CSV schema compatibility with existing `baselines.py`/`bicar.py`).
  - **Audit observation on `max_exp_frac=0.02`:** Line 125 of `exploration.py` carries the internal comment `# Hard cap on cumulative exploratory expenditure as fraction of total budget B`, which strictly gates only the **ex-ante** sum `probe_cost_usd + c_eff[m] <= 0.02 * B`. In realized CSVs, when a probe incurs a post-call billing surprise (`c_t > c_eff[m]`), realized `probe_cost_frac_B` occasionally exceeds `0.02` (mean `1.48%–2.12%`, max `9.26%` in `PB1`, `4.07%` in `PB2`, `4.77%` in `PB3`, `4.30%` in `PB4`, vs `EWMA-Periodic40` mean `11.26%–15.14%`, max `66.42%`). Paper/report text should describe `max_exp_frac` accurately as an *ex-ante* probe budget cap rather than an almost-sure realized cap.

---

## 4. Verification of `path_b_summary.json` & Statistical Analyses Against Raw CSVs

Written and executed an independent verification script recomputing all statistics directly from `pb1_lodo_controls_horizon.csv` (6,477 rows), `pb2_price_and_combined.csv` (1,404 rows), `pb3_retrospective_fb_autobench.csv` (1,928 rows), `pb4_fresh_external.csv` (5,216 rows), and `pb5_pareto.csv` (1,120 rows) without importing `path_b/src/stats.py`.

### 4.1 Exact Numerical Match Across All Summary Sections (`max|diff| = 0.00e+00`)
- **Disjoint Holm Families (`m = 6, 8, 6, 6, 7`, 33 tests total):** `max_fam_diff = 0.00e+00` across `n`, `wins`, `mean_diff_pp`, `wilcoxon_p`, `p_holm_family`, and `q_bh_family`.
- **Global Holm Sensitivity (33 tests):** `max_glob_diff = 0.00e+00`. Specifically verified the two global-Holm-significant (`< 0.05`) tests:
  - `Fresh_Pooled|Agg-Equal-Log`: raw exact/approx Wilcoxon $p = 0.00081176$, **`p_holm_global = 0.026788` (reported `0.02679`)**, `q_bh_global = 0.024822` (`n = 46`, `34/46` wins, `+1.1091 pp` vs `PD-Base`).
  - `Fresh_Pooled|Agg-FS-PerModel`: raw Wilcoxon $p = 0.00150434$, **`p_holm_global = 0.048139` (reported `0.04814`)**, `q_bh_global = 0.024822` (`n = 46`, `36/46` wins, `+1.3682 pp` vs `PD-Base`).
- **Spend Confounding Checks (5 checks):** `max_sc_diff = 0.00e+00`:
  - `PB1_AggFSPM_vs_PD`: $n=480$, $\Delta q = +0.1327\text{ pp}$, $\Delta \text{BR} = +0.002488$, Spearman $\rho = +0.0945$ ($p = 0.0385$).
  - `PB2_AggFSPM_vs_PD`: $n=90$, $\Delta q = +0.8392\text{ pp}$, $\Delta \text{BR} = +0.001752$, $\rho = -0.1344$ ($p = 0.2065$).
  - `PB2_EWMABA_vs_PD`: $n=90$, $\Delta q = +0.7611\text{ pp}$, $\Delta \text{BR} = +0.000130$, $\rho = -0.1962$ ($p = 0.0638$).
  - `PB4_AggFSPM_vs_PD`: $n=368$, $\Delta q = +0.6278\text{ pp}$, $\Delta \text{BR} = -0.000150$, $\rho = -0.0776$ ($p = 0.1376$).
  - `PB4_AggFSPME_vs_PD`: $n=368$, $\Delta q = +0.5205\text{ pp}$, $\Delta \text{BR} = -0.000206$, $\rho = -0.1630$ ($p = 0.0017$).
- **Budget Tail Quantiles (32 suite-method rows):** `max_tail_diff = 0.00e+00`.
- **PB-5 Matched-Spend Pareto Deltas (4 scenarios × 9 methods × 2 refs):** `max_par_diff = 0.00e+00`. Selected key deltas (`Agg-FS-PerModel` vs `PD-Base` / vs `EWMA-PM`):
  - `RB_MBPP_mixed`: `+2.2636 pp` / `+2.7087 pp`
  - `SP_5x_gpt4omini`: `+1.4993 pp` / `+0.0570 pp`
  - `SP_multi_prov_rev`: `+0.2976 pp` / `+0.0588 pp`
  - `Fresh_LLMRouterQA_hotpotqa_mixed`: `-0.0160 pp` / `+0.1194 pp`
- **Section-21 Ablations (3 suites × 8 pairs):** `max_ab_diff = 0.00e+00`:
  - On `PB4_Fresh` ($n=46$ cells): `Agg-FS-PerModel` beats `BiCaR-Shared` (`+1.2736 pp`, `29/46` wins, $p=0.00663$) and `BiCaR-Hier-Clip` (`+0.2448 pp`, `28/46` wins, $p=0.02085$), is statistically indistinguishable from `Agg-FS-Global` (`+0.0930 pp`, `p=0.35465`), `Agg-Equal-Log` (`+0.2591 pp`, `p=0.14225`), and `EWMA-PM` (`+0.1266 pp`, `19/46` wins, $p=0.96742$). Meanwhile `Agg-FS-PM+Explore` trails `Agg-FS-PerModel` by `-0.0825 pp` ($p=0.14467$) on `PB4_Fresh`, `-0.1156 pp` ($p=0.13086$) on `PB2_PriceComb`, and `-0.1298 pp` ($p=0.02734$) on `PB1_Ridge_Mixed`; `EWMA-BA-Explore` beats `EWMA-Periodic40` decisively (`+1.1626 pp`, $p<10^{-5}$ on `PB4_Fresh`; `+0.2635 pp`, $p=0.03711$ on `PB2_PriceComb`) but does not outperform `EWMA-PM` (`-0.0012 pp`, $p=0.95208$ on `PB4_Fresh`).
- **PB-1, PB-2, PB-3, and PB-4 Cluster Summaries:** `max_other_diff = 0.00e+00` across all splits, backbones, and schedules.

**Conclusion on Statistical Integrity:** [analyze_path_b.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/experiments/analyze_path_b.py) reported exact, unmanipulated numbers in [path_b_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/path_b_summary.json) with zero fabrication or cherry-picking. Both positive findings (decoupled `Agg-FS-PerModel` resolving `BiCaR-Hier-Clip` and `BiCaR-Shared` failure regimes and beating `PD-Base` on `PB4_Fresh` under global Holm) and negative/null findings (`Agg-FS-PerModel` vs `EWMA-PM` head-to-head null on `PB4_Fresh`; `AutoBench-2026-10` negative residual calibration under 50/15/35; exploration non-cut tax vs passive `Agg-FS-PerModel`) are faithfully preserved.

---

## 5. Clean-Room Deterministic Reproduction (`reproduce_path_b.py`)

Created and executed [reproduce_path_b.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/experiments/reproduce_path_b.py), which reloads raw parquet/CSV benchmarks (`SPROUT-o3mini`, `RouterBench-0shot`, `AutoBench-2026-10`, `FusionBench-Train`, `LLMRouterQA-NQPopQA`, `FusionBench-PartialTest`), fits `PromptFeaturizer` + `ExAnteRoutingPredictors` + token predictors from scratch, builds streaming counterfactuals, runs all methods, and compares **all 21 numeric columns** across **15 representative cells (185 method-cell rows)** spanning **all 9 suites** against `path_b/results/pb*.csv`:

| # | Suite & Cell | Rows | `max\|diff\|` (21 cols) |
|---|---|---:|---:|
| 1 | `PB1_LODO \| SPROUT-o3mini \| RAGBench \| split=202 \| ridge_dense \| bf=0.10 \| mixed_uniform \| s0` | 13 | `2.220e-16` |
| 2 | `PB1_LODO \| RouterBench-0shot \| Chinese-Eval \| split=303 \| hgb \| bf=0.35 \| ood_mid_burst \| s1` | 13 | `1.110e-16` |
| 3 | `PB1_LongHorizon5000 \| RouterBench-0shot \| Chinese-Eval_T5000 \| split=202 \| ridge_dense \| bf=0.20 \| s0` | 7 | `1.110e-16` |
| 4 | `PB2_TokenPriceDrift \| SPROUT-o3mini \| token_5x_gpt4omini \| split=202 \| ridge_dense \| s0` | 16 | `1.110e-16` |
| 5 | `PB2_TokenPriceDrift \| SPROUT-o3mini \| token_multi_provider_revision \| split=303 \| ridge_dense \| s1` | 16 | `1.110e-16` |
| 6 | `PB2_CombinedShift \| RouterBench-0shot \| RB_MBPP_mixed+5x_Yi34B \| split=202 \| ridge_dense \| s0` | 14 | `2.220e-16` |
| 7 | `PB2_CombinedShift \| SPROUT-o3mini \| SP_RAGBench_mixed+02x_claude35 \| split=101 \| ridge_dense \| s2` | 14 | `2.220e-16` |
| 8 | `PB3_AutoBench501535 \| AutoBench-2026-10 \| Deepseek-v4-flash-0731 \| split=202 \| ridge_dense \| bf=0.15 \| s1` | 7 | `1.110e-16` |
| 9 | `PB3_AutoBench501535 \| AutoBench-2026-10 \| Gpt-5.6-luna \| split=303 \| hgb \| bf=0.30 \| s2` | 7 | `1.110e-16` |
| 10 | `PB4A_LLMRouterQA_LODO \| LLMRouterQA-NQPopQA \| popqa \| split=202 \| ridge_dense \| bf=0.15 \| s0` | 14 | `2.220e-16` |
| 11 | `PB4B_LLMRouterQA_Price \| LLMRouterQA-NQPopQA \| QA_02x_Cut_RareExp \| split=101 \| ridge_dense \| s1` | 16 | `2.220e-16` |
| 12 | `PB4B_LLMRouterQA_Price \| LLMRouterQA-NQPopQA \| QA_Multi_Prov_Rev \| split=101 \| hgb \| s2` | 14 | `2.220e-16` |
| 13 | `PB4D_FusionBench_PartialTest \| FusionBench-PartialTest \| FB_PartialTest_MultiRev \| split=101 \| ridge_dense \| s0` | 14 | `2.220e-16` |
| 14 | `PB5_Pareto \| RB_MBPP_mixed \| bf=0.20 \| s2` | 10 | `1.110e-16` |
| 15 | `PB5_Pareto \| Fresh_LLMRouterQA_hotpotqa_mixed \| bf=0.28 \| s1` | 10 | `1.110e-16` |

**Overall Clean-Room Parity:** **15/15 cells (185/185 method-cell rows) passed**, with overall `max|diff| = 2.220e-16` (1 ULP float64 precision; threshold `< 1e-12`), completed in `356.18s` under single-thread BLAS.

---

## 6. Test Suite Execution (`pytest -q tests path_b/tests`)

- Collected **19 tests** (`13` original BiCaR/rescue tests in `tests/test_ospr_suite.py` and `tests/test_rescue_baselines.py`, plus `6` Path B tests in [test_path_b.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/tests/test_path_b.py)).
- Result: **`19 passed in 34.57s`** (`13/13` original + `6/6` Path B, zero skips, zero warnings/failures).
