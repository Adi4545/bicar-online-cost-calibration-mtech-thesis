# Adversarial Technical & Statistical Audit of the BiCaR Scientific Rescue

**Auditor:** Specialist Subagent R04 (Adversarial Rescue Reviewer)  
**Target Workspace:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/`  
**Scope:** `rescue/prospective_protocol.json`, `rescue/acquire_external_benchmarks.py`, `src/data/loaders.py`, `src/routing/baselines.py`, `src/routing/bicar.py`, `src/routing/policies.py`, `tests/test_rescue_baselines.py`, `rescue/run_rescue_experiments.py`, `rescue/analyze_rescue_results.py`, `rescue/results/*`, `paper/figures/fig9..fig12`, and `results/tables/table7..table10`.

---

## Executive Verdict

The Scientific Rescue engineering pipeline is **leakage-free**, **unit-consistent**, and **protocol-faithful** in its core data loading, train-only predictors, and prospective blind FusionBench evaluation. There are **no strawman baseline bugs** and **no post-FusionBench hyperparameter tuning**.

However, an adversarial review exposes **five major scientific/statistical caveats** and **five concrete table/figure defects** that must be fixed or disclosed explicitly in the paper and thesis to survive hostile peer review:

1. **`EWMA-PM` outperforms `BiCaR-Hier-Clip` on ALL pure API price-shock suites (`Suite 2A`, `Suite 2B`, `Suite 3B`) and on `FusionBench` `HistGBR` / `Ridge mixed_uniform`.** The formal `simplification_replan_trigger` returned `False` **only** because `BiCaR-Hier-Clip - EWMA-PM` on `Suite 1` `HistGBR mixed_uniform` was `+0.089 pp` (`p = 0.7695`, `6/10` wins), while the other 3 trigger terms (`FB HGB mixed`, `FB Shocks`, `S2B Drift`) were all negative (`-0.040 pp`, `-0.034 pp`, `-0.193 pp`).
2. **With a strong nonlinear ex-ante predictor (`HistGBR`), LODO quality gains largely evaporate (`p >= 0.49`).** `HistGBR` absorbs much of the surface-feature cost shift ex-ante (at `18.20 ms/query` vs `0.09 ms/query` for `Ridge`), leaving `BiCaR-Hier-Clip` at `+0.162 pp` (`6/10, p=0.5566`) on S1 and `+0.112 pp` (`5/8, p=1.0000`) on FusionBench.
3. **`Suite 4A` Contextual `AutoBench-2026-10` is severely small-$N$ unstable ($N=201$) and suffers up to `1.686x` budget tail overruns** (vs `TrueC-PD <= 1.023x`), driven by `6.3x` cross-split budget swings and extreme reasoning-model cost outliers (`Gpt-5.6-sol` up to `$0.523 = 317.6x b` in one call) that ex-ante `C_hat` under-predicts by `10x–36x`. All calibrated methods trail `PD-Base` on `AutoBench` quality (`0.9347–0.9353` vs `0.9355` Ridge; `0.9258–0.9265` vs `0.9284` HGB).
4. **MAE wins are `10/10` and `8/8` on `Ridge`, NOT on `HistGBR` (`9/10` and `7/8`).** Claiming universal `10/10` & `8/8` MAE improvement without distinguishing `Ridge` from `HistGBR` (or noting that `EWMA-PM` wins MAE on `S2A`, `S2B`, and `S3B` price shocks) is inaccurate.
5. **Tables 7–10 and Figure 11(b) contain formatting, syntax, labeling, and factual bugs:** broken unescaped `|` pipes in `table7` Markdown, raw `nan` strings in `table8`, mixed Ridge-quality / HGB-max-$B/b$ columns in `table9`, missing Pareto data in `table10_pareto_and_latency`, and `norm<=0.45` legend error in `fig11(b)` (`T=2500` had `0.47`).

---

## 1. Code, Leakage, Unit-Scaling, and Protocol Audit

### 1.1 Data Loaders (`src/data/loaders.py`) & Benchmark Acquisition (`acquire_external_benchmarks.py`)
- **PASS — `load_sprout_with_tokens`**: Exact token-to-USD reconstruction verified (`max |C - (in_tok * p_in + out_tok * p_out)/1e6| < 1e-12`), `43,012 x 14`, deduplicated by `prompt_hash`.
- **PASS — `load_fusionbench`**: Correctly converts `ulab-ai/FusionBench` micro-dollar `cost__*` to USD via `/ 1_000_000.0` (`6,286 x 20`, `C in (1e-7, 1.0)`). Verified SHA-256 of `data/raw/fusionbench_compact.parquet` matches `rescue/prospective_protocol.json` (`268d666fdf796b0d...`). Verified `0` `prompt_hash` overlap and `0` normalized-prefix-200 overlap with SPROUT and RouterBench (`acquire_external_benchmarks.py` lines 180–186).
- **PASS — `load_autobench_contextual`**: Joins `autobench_2026_questions.csv`, `matrix.parquet`, and `answers.parquet` cleanly (`N=201 x 20`), scales 0–5 judge score via `/ 5.0`, preserves raw question texts.
- **WARN — `FusionBench` `deepseek-r1` pricing non-proportionality**: While 19/20 FusionBench models match `(in_tok * p_in + out_tok * p_out)/1e6` identically, `deepseek-r1` has `C / nominal_bill` spanning `[0.2358, 0.3126]` (median `0.3022`). Suite 3B handles this via strictly train-only `eff_scale = np.median(ds_fb.C[tr_idx] / tr_bill_nom, axis=0)` (`run_rescue_experiments.py` lines 527–531), so there is **zero leakage**, though the remaining `~10%` per-prompt variance around `0.3022` adds slight noise to `Receipt-Scalar`/`Receipt-IO` on `deepseek-r1` shocks.

### 1.2 Baselines (`src/routing/baselines.py`) & Unit Tests (`tests/test_rescue_baselines.py`)
- **PASS — No strawman baselines**:
  - `none` is bit-identical to `run_bicar_policy(..., mode='none')` (verified across `pd_base`, `ema`, `pathwise` in `test_rescue_baselines.py`).
  - `running_avg_pm` and `ewma_pm` (`gamma_pm=0.95, reg_pm=2.0`) share the exact same `clip_y=3.0`, `clip_corr=[-2.2, 2.5]`, `enforce_hard_cap`, and `_step_pacer` dual update as `bicar_hier_clipped`.
  - `receipt_scalar` (`g_rc=0.60`) and `receipt_io` (`g_io=0.70`, `reg_io=1e-4` with prior centered at `p_0` via `P_prior = diag(reg_io / p0^2)`) are properly scaled (`x_tok = tok / 1000`, `bill_k = c_t * 1000`).
  - `bicar_hier_clipped` cleanly adds the 1-line cross-residual clipping (`np.clip(..., -clip_y, clip_y)`) to both `target_sh` and `rem_y`, guaranteeing Theorem 2's uniform norm ceilings across all suites (`max_w_sh_norm <= 0.7387`, `max_w_m_norm <= 1.1200` across all 23,320 rescue runs).
- **PASS — Unit Tests**: `pytest tests/test_rescue_baselines.py -v` passes `5/5` in `2.47s`.

### 1.3 Runner & Protocol Fidelity (`rescue/run_rescue_experiments.py` vs `prospective_protocol.json`)
- **PASS — Zero train/test leakage**:
  - `PromptFeaturizer` (`TF-IDF`, `SVD`, `StandardScaler`), `ExAnteRoutingPredictors`, `fit_token_predictor` (Duan smearing on `log1p`), `prior_c`, `prior_q`, and `eff_scale` fit strictly on `id_train` (`tr`). `lam0` is calibrated strictly on `id_val` (`va`) in Suites 1, 2, 3, 4B, and 5.
  - `make_lodo_splits` and `prepare_fold_multi_backbone` enforce strict zero `prompt_hash` intersection across `tr`, `va`, `te_id`, `te_oo`.
- **PASS — Zero post-FusionBench hyperparameter tuning**: Frozen parameters in `prospective_protocol.json` match `state/experimental_protocol.json` (`1.0_FROZEN`) and `run_rescue_experiments.py` identically (`max_features=10000`, `svd_dim=48`, `ctx_svd_dim=8`, `ridge_alpha=10.0`, `pm_cols=(3,)`, `gamma_sh=0.992`, `gamma_m=0.985`, `reg_sh=30.0`, `reg_m=15.0`, `clip_y=3.0`, `clip_corr=[-2.2, 2.5]`, `resolve_every=5`, `eta=0.02`, `ewma_pm=(0.95, 2.0)`).
- **WARN — Minor protocol deviations in `Suite 4A` (`AutoBench-2026-10`)**:
  - Due to `N=201` (`n_tr=100`), `run_suite4_autobench_and_holdouts` calibrates `lam0` in-sample on `tr` (`Qh_tr, Ch_tr, ds_ab.C[tr]`) rather than a held-out `va` set, and uses `PromptFeaturizer(max_features=5000, svd_dim=32)` instead of `(10000, 48)`. Neither creates test leakage (`va_te` is untouched), but both should be documented.
- **WARN — Sub-cluster correlation in `Suite 2B` and `Suite 3B`**:
  - `S2B` (`n=15` = 5 target models × 3 drift types) and `S3B` (`n=12` = 4 target models × 3 shock types) treat `(target_model, shock_type)` cells as independent clusters, even though the 3 shock types for a given model share the same test prompt pool and `split_seeds`. When clustered strictly by model (`n=4` in `S3B`, saved in `shocks_n4_models_post_vs_PD`), exact two-sided Wilcoxon has `p_min = 0.125`, so none of the `n=4` tests can reach `p < 0.05`.

---

## 2. Empirical Reality Check: `EWMA-PM` vs `BiCaR-Hier-Clip` vs `BiCaR-Shared`

### 2.1 Where `EWMA-PM` Matches or Outperforms `BiCaR-Hier-Clip` (Must NOT Be Hidden)
| Regime / Benchmark | `EWMA-PM` vs `PD-Base` | `BiCaR-Hier-Clip` vs `PD-Base` | `Hier-Clip - EWMA` | Winner |
|---|---:|---:|---:|---|
| **S2A: SPROUT Token-Table (`post_quality`)** | `+0.59 pp` (`0.8383`) | `+0.52 pp` (`0.8375`) | **`-0.075 pp`** (MAE `0.435` vs `0.477`) | **`EWMA-PM`** |
| **S2B: Bill Drift (`n=15`, `post_quality`)** | `+0.78 pp` (`14/15, p=0.0001`) | `+0.59 pp` (`15/15, p=0.0001`) | **`-0.193 pp`** (MAE `0.320` vs `0.358`) | **`EWMA-PM`** |
| **S3B: FusionBench Shocks (`n=12`, `post_quality`)** | `+0.24 pp` (`9/12, p=0.0771`) | `+0.20 pp` (`7/12, p=0.0830`) | **`-0.034 pp`** (MAE `0.258` vs `0.263`) | **`EWMA-PM`** (`Receipt-Scalar +0.31 pp`) |
| **S3A: FB LODO `Ridge mixed_uniform` (`n=8`)** | `+0.371 pp` (`8/8, p=0.0078`) | `+0.276 pp` (`7/8, p=0.0156`) | **`-0.095 pp`** | **`EWMA-PM`** |
| **S3A: FB LODO `HistGBR Pooled` (`n=8`)** | `+0.157 pp` (`3/8, p=0.9453`) | `+0.112 pp` (`5/8, p=1.0000`) | **`-0.045 pp`** | **`EWMA-PM`** (both null vs PD) |
| **S3A: FB LODO `HistGBR mixed_uniform` (`n=8`)** | `+0.098 pp` (`3/8, p=0.7422`) | `+0.058 pp` (`4/8, p=0.8438`) | **`-0.040 pp`** | **`EWMA-PM`** (both null vs PD) |
| **S5: Pareto `SP_5x_gpt4omini` (matched spend)** | — | `+1.168 pp` vs PD | **`-0.058 pp`** (`-1.85 pp` at `bf=0.06`) | **`EWMA-PM`** |
| **S5: Pareto `FB_MBPP_mixed` (matched spend)** | — | `+1.056 pp` vs PD | **`-0.098 pp`** | **`EWMA-PM`** |

**Simplification Re-Plan Trigger Assessment (`prospective_protocol.json`):**  
`simplification_replan_trigger["fired"]` is `False` **by a razor-thin margin**: `EWMA-PM` beat `BiCaR-Hier-Clip` on `3/4` trigger metrics (`FB HGB mixed: -0.040 pp`, `FB Shocks: -0.034 pp`, `S2B Drift: -0.193 pp`), failing the conjunction solely on `S1 HGB mixed` (`+0.089 pp`, `p = 0.7695`, `6/10` wins). **Implication:** For **stationary/stepwise per-model API price shifts**, a 3-line scalar `EWMA-PM` (`gamma=0.95`) is simpler, faster (`0.045 ms` vs `0.102 ms`), and empirically **superior** to `BiCaR-Hier-Clip` because `BiCaR`'s shared context block `w_sh` (`19` parameters) temporarily leaks single-model price shocks across other arms and across prompt covariates before `w_m` absorbs them.

### 2.2 Where `BiCaR` (`BiCaR-Hier-Clip` & `BiCaR-Shared`) Genuinely Wins
1. **Suite 1 (`SPROUT+RouterBench`, `n=10` domains) Multi-Split LODO:**
   - `Ridge Pooled`: `BiCaR-Shared` `+0.225 pp` (`7/10, p=0.0273`), `BiCaR-Hier-Clip` `+0.155 pp` (`6/10, p=0.1602`), while `EWMA-PM` is **negative** (`-0.076 pp`, `3/10, p=0.4922`). `Hier-Clip - EWMA = +0.231 pp` (`7/10, p=0.0645`); on `mixed_uniform`, `Hier-Clip - EWMA = +0.337 pp` (`6/10, p=0.1602`).
   - `HistGBR mixed_uniform`: `BiCaR-Shared` `+0.260 pp` (`7/10`), `BiCaR-Hier-Clip` `+0.157 pp` (`7/10`) vs `EWMA-PM` `+0.068 pp` (`6/10`); `Hier-Clip - EWMA = +0.089 pp` (though `p = 0.7695`).
2. **Suite 5 Matched-Spend Pareto Gains (`RB_MBPP_mixed` & `FB_5x_deepseekr1`):**
   - `RB_MBPP_mixed`: `BiCaR-Hier-Clip` beats `EWMA-PM` by **`+1.851 pp` at matched spend** (`+1.886 pp` unmatched across `bf=0.06..0.50`, `+1.942 pp` matched vs `PD-Base`). Because `MBPP` induces `4x–12x` cost inflation uniformly on code queries, per-model `EWMA-PM` cannot distinguish code vs English queries and fails (`-0.15 pp` vs `PD-Base`), while `BiCaR`'s context block separates them immediately.
   - `FB_5x_deepseekr1`: `BiCaR-Hier-Clip` beats `EWMA-PM` by **`+0.181 pp` at matched spend** (`+0.229 pp` unmatched, `+0.341 pp` matched vs `PD-Base`).
3. **Suite 4B Clean Zero-Overlap Holdouts (`n=10` domains, plus 7 virgin-to-both-pilots domains):**
   - `Ridge mixed_uniform (n=10)`: `BiCaR-Hier-Clip` `+0.372 pp` (`7/10, p=0.1055`) and `BiCaR-Shared` `+0.323 pp` (`8/10, p=0.0137`) vs `EWMA-PM` `+0.039 pp` (`5/10, p=0.8457`). On the 7 virgin domains, `BiCaR-Hier-Clip` (`0.7589`) / `BiCaR-Shared` (`0.7592`) beat `EWMA-PM` (`0.7546`) by `+0.43–0.46 pp`.
   - `HistGBR mixed_uniform (n=10)`: `BiCaR-Hier-Clip` `+0.231 pp` (`7/10, p=0.1602`) vs `EWMA-PM` `+0.112 pp` (`6/10, p=0.4922`).
4. **FusionBench `Ridge` `Pooled` & `ood_mid_burst` (`n=8` domains):**
   - `Ridge Pooled`: `BiCaR-Hier-Clip` `+0.328 pp` (`7/8, p=0.0234`) vs `EWMA-PM` `+0.290 pp` (`6/8, p=0.2500`).
   - `Ridge ood_mid_burst`: `BiCaR-Hier-Clip` `+0.380 pp` (`7/8, p=0.0391`) vs `EWMA-PM` `+0.208 pp` (`3/8, p=0.8125`).
5. **Log-Cost Calibration Accuracy (MAE `cal < raw`):**
   - `Ridge`: **`10/10` (`p=0.0020`, `-0.161`)** on S1 and **`8/8` (`p=0.0078`, `-0.088`)** on FusionBench.
   - `HistGBR`: **`9/10` (`p=0.0039`, `-0.081`)** on S1 and **`7/8` (`p=0.0156`, `-0.037`)** on FusionBench (fails on `boolq`, `+0.0004`).
   - Against `EWMA-PM`, `BiCaR-Hier-Clip` achieves lower `log_cost_mae_cal` on `10/10` (`p=0.0020`) S1 Ridge, `9/10` (`p=0.0039`) S1 HGB, `6/8` (`p=0.0547`) FB Ridge, and `5/8` (`p=0.1094`) FB HGB.

### 2.3 Required Paper/Thesis Framing
The manuscript **must not** present `BiCaR-Hier-Clip` as a universally dominant replacement for `EWMA-PM`. Instead, adopt a disciplined two-regime framing:
- **Regime A (Pure per-model API price drift / stationary query distribution):** Recommend `EWMA-PM` (`gamma=0.95`) — or `Receipt-Scalar`/`Receipt-IO` when token tables are logged — as the optimal minimal solution (`+0.59 to +0.78 pp` on S2A/S2B, beating `BiCaR-Hier-Clip` with `O(M)` state).
- **Regime B (Prompt-context domain shifts or joint domain + price shifts under fast linear predictors):** `EWMA-PM` fails on context-driven shifts (`-0.08 pp` S1 Ridge, `0.00 pp` on `RB_MBPP`), where `BiCaR`'s context block (`w_sh^T psi(x)`) is essential (`+0.31–0.37 pp` LODO, `+1.85 pp` `RB_MBPP` matched spend, `10/10` & `8/8` Ridge MAE reduction).
- **Backbone Caveat (`HistGBR`):** Disclose explicitly that upgrading the ex-ante predictor from `Ridge` (`0.09 ms/query`) to `HistGBR` (`18.20 ms/query`, `197x` slower) absorbs most surface-feature cost variation ex-ante and shrinks LODO quality gains to `+0.06–+0.16 pp` (`p >= 0.49`).

---

## 3. Suite 4A Contextual `AutoBench-2026-10` Tail-Overrun Diagnosis

On `AutoBench-2026-10`, `budget_ratio` hits `1.391` (`RunningAvg-PM`), `1.531` (`PD-Base`), `1.620` (`BiCaR-Shared`), `1.623` (`EWMA-PM`), and **`1.686` (`BiCaR-Hier` / `BiCaR-Hier-Clip`)**, while `TrueC-PD` stays at **`<= 1.023`**. Note that `95%` of AutoBench runs stay `<= 1.071` (`median = 0.951`), so `1.686` is a `5%` upper-tail phenomenon driven by three concrete mechanisms verified on the worst cell (`split_seed=505`, `hgb`, `bf=0.15`, `Gpt-5.6-luna 5x`, `seed=3`):

1. **Small-$N$ (`N=201`, `n_train=100`) target-budget instability (`6.3x` swing):** On splits `101/202`, `s0 = Gpt-5.6-sol` (`tr_c = $0.053–$0.063`), giving `b_0.15 = $0.0081–$0.0097`. On splits `303/404/505`, `s0 = Qwen3.8-max` (`tr_c = $0.0094–$0.0122`), collapsing `b_0.15` to **`$0.00154–$0.00199`**.
2. **Extreme reasoning-model single-query cost spikes + ex-ante under-prediction:** `Gpt-5.6-sol` reaches `$0.658` per query (`318x–400x` the split-505 `b_0.15 = $0.001646`). With only `100` training rows, `HistGBR` severely under-predicts rare reasoning spikes (`Ch_te / C_true` 1st percentile is `0.118x`).
3. **Why `enforce_hard_cap` fails to prevent single-call budget blowouts:** In the traced worst run (`b=$0.001646`, `total_budget=$0.6585`, `c_fallback=$0.000173`), at `t=361` the affordability gate (`c_eff <= max_aff * 1.15`) saw predicted `C_hat = $0.0333` and allowed `Gpt-5.6-sol`, which then billed **`$0.5229` (`317.6x b`, `79%` of the entire 400-query stream budget!)** in a single query. Subsequent steps (`t=362..399`) triggered forced fallback (`hard_cap_fallback_rate = 0.095`), but since `Gpt-oss-120b` itself costs `~$0.00019`, total spend ended at `1.686x b`. `TrueC-PD` avoids this **only** because it inspects `C_true = $0.5229` ex-ante and blocks the call via `enforce_hard_cap`.

**Consequence:** Contextual `AutoBench-2026-10` (`N=201`) has near-ceiling accuracies (`~0.93+`) and extreme heavy-tailed reasoning outliers; **none** of the online calibrators improve over `PD-Base` (`0.9347–0.9353` vs `0.9355` Ridge; `0.9258–0.9265` vs `0.9284` HGB). It must be reported strictly as a small-$N$ negative/stress-test result motivating ex-ante tail-cost safety caps (e.g., UCB cost padding).

---

## 4. Exhaustive Table (`table7..table10`) & Figure (`fig9..fig12`) Audit

### Concrete Defects Requiring Fixes (`FIX`)
| Artifact | Severity | Exact Defect | Required Fix |
|---|---|---|---|
| `table7_clustered_stats_and_baselines.md` | **FIX** | Unescaped `|` inside column 1 (`SPROUT+RB (n=10) \| Ridge \| Pooled`) splits every data row into **8 Markdown cells** against a **6-column header**, breaking GFM rendering. | Replace internal `|` with `, ` or `/` in `analyze_rescue_results.py` line 426–433. |
| `table8_rich_price_drift_and_receipts.{md,tex}` | **FIX** | Prints raw `nan` for `PD-Base` and `TrueC-PD` in `Post-Warmup MAE`. | Format `NaN` as `--`. |
| `table9_fusionbench_prospective_and_holdouts.{md,tex}` | **FIX** | Column `AutoBench Context Q (Max B/b)` silently pairs **Ridge-only `post_quality`** (`0.9355`, `0.9347`) with **cross-backbone (HGB-driven) max `B/b`** (`1.686`, `1.623`, `1.620`), and `Holdouts Mixed` omits that values are Ridge-only (`HGB` omitted). | Explicitly label Ridge vs HGB (or split into `Ridge Post Q (Max B/b)` and `HGB Post Q (Max B/b)`). |
| `table10_pareto_and_latency.{md,tex}` | **FIX** | Named `table10_pareto_and_latency` but contains **zero Pareto data** (only raw snake_case latency keys like `featurizer_single_query_ms`). | Add Suite 5 matched-spend Pareto summary rows (4 scenarios) alongside latency, and use clean display names. |
| `fig11_hgb_multisplit_and_rls_t5000.png` | **WARN/FIX** | Panel (b) legend states `BiCaR-Hier-Clip (norm<=0.45)`, which is false for `T=2500` where `m3_math_audit_and_simplification.md` Table B shows `Worst ||w_sh||_2 = 0.47`. Panel (b) also hardcodes Table B values instead of reading a JSON artifact. | Update legend to `norm<=0.47` (or `<=0.50`) and read from a verified JSON if regenerated. |

### Verified Alignments (`PASS` / `WARN`)
- **PASS — `table7` numerical values**: All 32 rows (`mean_diff`, `wins`, `wilcoxon_p`, `95% CI`) match `rescue_summary.json` to 3–4 decimals.
- **PASS — `table8` numerical values**: All `S2A` means (`mean_quality`, `post_quality`, `budget_ratio`, `log_cost_mae_cal`) and `S2B` (`n=15`) stats match `rescue_summary.json`.
- **PASS — `table9` FB Shocks (`n=12`) & Holdouts (`n=10`, Ridge)**: Exact match to `rescue_summary.json`.
- **PASS — `table10` latency values**: All 8 timing values and ratios relative to `1.53850 + 0.09250 = 1.63100 ms` match `rescue_suite5_latency.json`.
- **PASS — `fig9`, `fig10`, `fig11(a)`, `fig12(b)`**: All plotted bar heights and text annotations align with `rescue_summary.json` and source CSVs.
- **WARN — `fig12(a)` scenario selection**: Plots `SP_5x_gpt4omini` (where `EWMA-PM` leads at tight spend) while omitting `RB_MBPP_mixed` (where `BiCaR-Hier-Clip` leads by `+1.85 pp` at matched spend). Consider multi-panel or explicit cross-reference to `RB_MBPP_mixed`.

---

## 5. Summary Checklist (PASS / WARN / FIX)

- **PASS**: Zero train/test leakage across all loaders, `PromptFeaturizer`, `ExAnteRoutingPredictors`, Duan token predictors, `eff_scale` (`S3B`), and `id_val` `lam0` calibration (except in-sample `lam0` on `S4A`).
- **PASS**: Exact FusionBench SHA-256 verification and `0` hash / `0` prefix-200 overlap with SPROUT and RouterBench; zero post-FusionBench hyperparameter changes.
- **PASS**: Non-strawman baselines (`running_avg_pm`, `ewma_pm`, `receipt_scalar`, `receipt_io`) and `bicar_hier_clipped` verified (`5/5` unit tests passing; uniform norm bounds `<= 0.74 / 1.12` across all 23,320 runs).
- **WARN (Critical Framing)**: `EWMA-PM` outperforms `BiCaR-Hier-Clip` on `S2A`, `S2B` (`-0.19 pp`), `S3B` (`-0.03 pp`), `FB HGB` (`-0.04 pp`), and `FB Ridge mixed_uniform` (`-0.10 pp`); `HistGBR` reduces LODO quality gains to statistical null (`p >= 0.49`). Must frame `EWMA-PM` vs `BiCaR` honestly as a 2-regime trade-off (price drift vs query-context shift).
- **WARN (`AutoBench S4A`)**: `N=201` instability + `318x b` single-call outlier (`C_hat` under-prediction) causes `1.39–1.69x` tail budget ratios and negative calibration deltas vs `PD-Base`.
- **WARN (MAE claim precision)**: `log_cost_mae_cal < log_cost_mae_raw` is `10/10` & `8/8` on **Ridge**, and `9/10` & `7/8` on **HistGBR**.
- **FIX**: Broken `|` table syntax in `table7.md`; raw `nan` in `table8.{md,tex}`; Ridge-Q / HGB-max-$B/b$ mismatch in `table9.{md,tex}`; missing Pareto rows in `table10_pareto_and_latency.{md,tex}`; `norm<=0.45` -> `0.47` legend fix in `fig11(b)`.
