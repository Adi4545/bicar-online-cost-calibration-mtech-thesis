# Root-Cause Failure Analysis & Dev-Only Error Decomposition — Project Omega Absolute $\infty$

**Auditor:** Method Registry & Failure Auditor (Divisions A+B: Roles 02, 07–12)  
**Date:** `2026-11-26`  
**Strict Quarantine Compliance:** Empirical error-decomposition experiments below inspect **ONLY** dev split `101` of `SPROUT-o3mini` (`RAGBench` LODO) and `RouterBench-0shot` (`MBPP` LODO), plus the first `50%` train (`n=100`) / `25%` dev (`n=50`) fold (seed `101`) of `AutoBench-2026-10`. Splits `{202, 303}`, `FusionBench`, `LLMRouter-QA-Bench`, and the final `25%` `AutoBench` fold were **not accessed**. All Python runs used `VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.

---

## 1. Executive Summary of Root Causes

Across `24,025` Rescue v3 runs, `16,145` Path B evaluation runs, and our new dev-only (`split 101`) error-decomposition audit, **four structural gaps** explain why every prior router (`BiCaR-Hier-Clip`, `Agg-FS-PerModel`, `StaleArmExplorer`, `Receipt-IO`, and static `p99Guard`) failed to achieve universal dominance:

1. **Monolithic Log-Cost Regression Conflates Deterministic Prompt Length ($R^2 \approx 0.97$) with Stochastic Output/Reasoning Length ($R^2 \approx 0.22–0.50$):** On `SPROUT` and `AutoBench`, exact token-tariff identity holds (`max_rel_err = 3.56e-16` on `SPROUT`; median dev tariff $R^2 = 0.9989$ on `AutoBench`), and output/reasoning tokens generate **`62.63%`** (`SPROUT`) to **`~93%+`** (`AutoBench`) of total dollar spend. Predicting monolithic $\log C$ destroys the exact deterministic input-token signal.
2. **Extreme Heavy-Tail Outliers Dominate Squared Error (`64%–89%` in Top 1%, `89%–99%` in Top 5%):** Both `Ridge` and `HistGBR` ex-ante predictors minimize squared error on log-cost and apply multiplicative Duan smearing, causing single reasoning/verbosity spikes (`p99/median = 42.9x–47.9x`, `max/median = 84.6x–229.5x`) to dominate error budgets and induce `1.686x` cumulative budget overruns that static `train_p99_guard` fails to contain (`1.288x` in `PB3`).
3. **Decision-Boundary Queries Drive `62%–100%` of Routing Quality Loss While Calibration Optimizes Unweighted MAE:** Under calibrated `PD-Base` (`split 101`), `62.3%` (`SPROUT`), `64.2%` (`RouterBench`), and `100.0%` (`AutoBench`) of routing quality loss relative to `TrueC-PD` occurs on queries with normalized top-2 score gap `< 0.05`. Unweighted log-MAE improvements (e.g., `BiCaR-Hier-Clip` `10/10` MAE wins, `Agg-FS-PerModel` dev `LogMAE=0.3578`) fail to translate reliably into routing quality.
4. **Prior Path B / BiCaR Repairs Introduced Worse Structural Defects:** `BiCaR-Hier-Clip` suffered `75/173` shared-intercept leakage + `3.40x` adaptation lag; `Agg-FS-PerModel` suffered residual-to-routing misalignment, per-arm weight inertia, and `9.33x` CPU latency (`0.664 ms/q`); and `StaleArmExplorer` paid a `1.1%–2.6%` non-cut misallocation tax (`-0.08` to `-0.13 pp` loss out-of-sample).

---

## 2. Error-Decomposition Findings (Dev Split `101` Only)

### 2.1 Predictable Input-Token Variance vs. Unpredictable Output/Reasoning Variance

Using `PromptFeaturizer` (`max_features=10000, svd_dim=48, random_state=101`) and train-only `Ridge(alpha=10.0)` / `HistGBR(max_iter=80, max_depth=5, lr=0.08)` on `SPROUT` dev `101` (`RAGBench` LODO: `n_tr=24,810, n_dv=9,932, M=14`) and `AutoBench-2026-10` dev `101` (`n_tr=100, n_dv=50, M=20`):

| Dataset (`split 101`) | Backbone | $R^2(\log(1+\text{in\_tok}))$ | $R^2(\log(1+\text{out\_tok}))$ | $R^2(\log(1+\text{reas\_tok}))$ | $R^2(\log C)$ | Mean Dollar Share (`in` / `out+reas`) | Variance Share (`Var(c_in)/Var(C)` / `Var(c_out+reas)/Var(C)`) |
|---|---|---:|---:|---:|---:|---|---|
| **SPROUT-o3mini** (`RAGBench`) | `Ridge` | **`0.9708`** | `0.2779` | — | `0.4549` | `37.37%` / **`62.63%`** | `56.92%` / `51.44%` (`2Cov = -8.35%`) |
| **SPROUT-o3mini** (`RAGBench`) | `HistGBR` | **`0.9333`** | `0.4958` | — | `0.5342` | `37.37%` / **`62.63%`** | Exact identity `max_rel_err = 3.56e-16` |
| **AutoBench-2026-10** (`50/25` dev) | `Ridge` | **`0.9682`** | `0.3186` | `0.2186` *(19m)* | `0.2986` | `6.95%` / **`~93.05%`** *(OLS `99.08%`)* | `0.75%` / **`~99%+`** *(OLS median tariff $R^2=0.9989$)* |
| **AutoBench-2026-10** (`50/25` dev) | `HistGBR` | **`0.9142`** | `0.1625` | `0.1231` *(19m)* | `0.1514` | `6.95%` / **`~93.05%`** | Overfits small `n_tr=100` on out/reas |

**Mechanistic Implication:**
- Input token count is **almost purely deterministic** from prompt text (`R^2 = 0.968–0.971` with linear Ridge).
- Output and reasoning tokens are **highly stochastic** (`R^2 = 0.28–0.50` on SPROUT; `0.12–0.32` on AutoBench) and drive `62.6%–99%` of dollar expenditure.
- Monolithic $\log C$ regression blurs deterministic input billing with stochastic reasoning billing, and multiplying `log1p(out_tok)` predictions by Duan smearing inflated `Receipt-IO`'s `out_tok_hat` by **`1.37x–1.89x`** in `S2A` (`rescue_v3/root_cause_and_mechanism_report.md`). This directly motivates **Family A/D**: predicting `in_tok` and `out_tok` separately with unbiased positive-support models (`GammaGLM` / `TweedieGLM` / `QuantileLinear` / `Huber`) and applying factorized `(p_in, p_out)` online calibration.

### 2.2 Heavy-Tail Outlier Share Across `SPROUT`, `RouterBench`, and `AutoBench` Dev

| Dataset (`split 101`) | Cost Tail (`p99/med`, `max/med`) | Backbone | Top-1% Share (`SqUSD` / `AbsUSD` / `SqLog`) | Top-5% Share (`SqUSD` / `AbsUSD` / `SqLog`) |
|---|---|---|---|---|
| **SPROUT-o3mini** | `42.92x`, `227.7x` | `Ridge` | **`68.32%`** / `21.05%` / `13.36%` | **`89.25%`** / `49.13%` / `36.29%` |
| **SPROUT-o3mini** | `42.92x`, `227.7x` | `HistGBR` | **`80.31%`** / `27.18%` / `17.37%` | **`93.71%`** / `53.54%` / `44.91%` |
| **RouterBench-0shot** | `46.42x`, `229.5x` | `Ridge` | **`78.60%`** / `38.90%` / `29.94%` | **`98.83%`** / `76.33%` / `89.89%` |
| **RouterBench-0shot** | `46.42x`, `229.5x` | `HistGBR` | **`88.51%`** / `46.86%` / `45.61%` | **`99.28%`** / `80.25%` / `84.20%` |
| **AutoBench-2026-10** | `47.94x`, `84.6x` | `Ridge` | **`78.48%`** / `30.71%` / `10.41%` | **`96.03%`** / `60.65%` / `33.42%` |
| **AutoBench-2026-10** | `47.94x`, `84.6x` | `HistGBR` | **`64.12%`** / `23.77%` / `9.80%` | **`91.28%`** / `53.59%` / `30.97%` |

**Mechanistic Implication:**
- `64%–89%` of total squared dollar error comes from the **top 1%** of predictions, and `89%–99.3%` from the **top 5%**.
- This explains why L2-trained offline predictors (`Ridge`, `HistGBR` squared-error) and unclipped/linear online estimators (`EWMA-PM`, `BiCaR-Shared`) are distorted by rare spikes, and why deterministic ex-ante budget caps fail (`Proposition 5`: `1.686x` `AutoBench`, `1.106x` `S2B`, `1.100x` `PB2`). It directly motivates **Huberized / Median / Quantile estimators** (Families A–C) and **online Adaptive Conformal Inference (`ACI-QuantileGuard`)** (Family E).

### 2.3 Decision-Boundary vs. Large-Margin Query Error Share (`PD-Base` on Dev `101`)

Running calibrated `PD-Base` (`bf=0.20, eta=0.02`, `ridge_dense` predictors) vs. `TrueC-PD` on dev `101` (`T=1500, pi_ood=0.40, mixed_uniform` for `SPROUT` and `RouterBench`; `T=50` dev stream for `AutoBench`):

| Dataset (`split 101`) | Gap Definition (`< 0.05`) | Boundary Share (`%` Queries) | Settled Share (`%` Queries) | `PD-Base` vs `TrueC-PD` | Quality Loss Share: **Boundary** vs **Settled** (vs `TrueC-PD`) | Loss Share vs `MaxQ` |
|---|---|---:|---:|---|---|---|
| **SPROUT-o3mini** (`RAGBench`) | Normalized gap `< 0.05` | **`64.80%`** (`n=972`) | `35.20%` (`n=528`) | `0.8769` vs `0.8867` | **`62.3%`** vs `37.7%` | `63.5%` vs `36.5%` |
| **SPROUT-o3mini** (`RAGBench`) | Raw gap `< 0.05` | **`79.13%`** (`n=1187`) | `20.87%` (`n=313`) | `0.8769` vs `0.8867` | **`101.4%`** vs `-1.4%` | `77.1%` vs `22.9%` |
| **RouterBench-0shot** (`MBPP`) | Normalized gap `< 0.05` | **`41.73%`** (`n=626`) | `58.27%` (`n=874`) | `0.6396` vs `0.6694` | **`64.2%`** vs `35.8%` (`1.54x` concentration) | `41.8%` vs `58.2%` |
| **RouterBench-0shot** (`MBPP`) | Raw gap `< 0.05` | **`62.00%`** (`n=930`) | `38.00%` (`n=570`) | `0.6396` vs `0.6694` | **`75.4%`** vs `24.6%` | `66.2%` vs `33.8%` |
| **AutoBench-2026-10** (`dv50`) | Normalized gap `< 0.05` | **`62.00%`** (`n=31`) | `38.00%` (`n=19`) | `0.9472` vs `0.9492` | **`100.0%`** vs `0.0%` | `66.3%` vs `33.7%` |
| **AutoBench-2026-10** (`dv50`) | Raw gap `< 0.05` | **`100.00%`** (`n=50`) | `0.00%` (`n=0`) | `0.9472` vs `0.9492` | **`100.0%`** vs `0.0%` | `100.0%` vs `0.0%` |

**Mechanistic Implication:**
- `62%–100%` of routing quality loss vs `TrueC-PD` is concentrated on decision-boundary queries (`gap < 0.05`), even when boundary queries are a minority (`41.73%` on `RouterBench:MBPP` produce `64.2%` of the quality loss).
- Yet all previous calibrators (`BiCaR-Shared`, `BiCaR-Hier-Clip`, `EWMA-PM`, `Agg-FS-PerModel`) optimize **unweighted** log-cost error across all queries equally—explaining why `BiCaR-Hier-Clip` won `10/10` log-MAE reductions (`p=0.0020`) while losing routing quality on price shocks and failing to beat `BiCaR-Shared` on LODO. This directly motivates **Family E: `Margin-Weighted Calibration`**.

---

## 3. Exact Root Causes of Original BiCaR & Path B Failures

### 3.1 `BiCaR-Hier` / `BiCaR-Hier-Clip`: `75/173` Leakage + `3.40x` Lag + Timescale Mismatch
Verified in [bicar.py:146-257](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/bicar.py#L146-L257), [baselines.py:152-310](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/baselines.py#L152-L310), and [v3_diagnostics_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue_v3/v3_diagnostics_summary.json):
1. **Permanent Collinear Shared-Intercept Leakage:** Both `Psi` and `Psi_m` include an intercept column (`1.0`). With `c_sh = (1 - 0.992)*30 = 0.24` and `c_m = (1 - 0.985)*15 = 0.225`, alternating Gauss-Seidel updates admit the exact steady-state shared intercept leakage:
   $$w_{\text{sh}}^* = \frac{c_m}{(1 + c_{\text{sh}})(1 + c_m) - 1} p_1 \Delta = \frac{75}{173} p_1 \Delta \approx 0.4335\, p_1 \Delta.$$
   In the finite-step 2-arm warm-start trace (`Delta = ln 5 = 1.60944`), at hit $k=30$, `w_sh` leaks `+0.21224` nats (`+19.14%` net cost inflation onto unshocked arms after subtracting `wm2 = -0.03708`), shrinking relative separation to `0.47664` nats vs `EWMA-PM` `1.14908` nats.
2. **`3.40x` Slower Event-Time Forgetting & `7.5x` Heavier Shrinkage:** `BiCaR-Hier` uses `gamma_m=0.985` (half-life **`45.86` visits**, $n_\infty = 66.67$) and `reg_m=15.0` (ceiling `81.63%`) vs `EWMA-PM` `gamma_pm=0.95` (half-life **`13.51` visits**, $n_\infty = 20.0$) and `reg_pm=2.0` (ceiling `90.91%`). At $k=1$, `EWMA-PM` achieves `3.07x–3.74x` faster separation (`0.0732` vs `0.0196`).
3. **Wall-Clock vs. Event-Time Decay Asymmetry:** `A_sh` decays on every query (`gamma_sh=0.992`), while `A_m[m_t]` decays only when arm `m_t` is selected, guaranteeing `w_sh` absorbs any sudden single-arm shock first.
4. **Empirical Consequence:** `BiCaR-Hier-Clip` loses to `EWMA-PM` on `8/9` pooled shock models (`-0.123 pp`, exact Wilcoxon `p=0.0117`; `0/8` excluding `deepseek-r1`, `p=0.0078`) and `5/5` `S2B` models (`-0.193 pp`).

### 3.2 `Agg-FS-PerModel`: Dilution, Weight Inertia & `9.33x` Step Latency
Verified in [aggregation.py:26-139](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/aggregation.py#L26-L139), [hostile_peer_review.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/hostile_peer_review.md), and [path_b_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/path_b_summary.json):
1. **Loss-Function Misalignment (MAE vs. Decision Boundary):** `ExpertAggregator.update` scores experts by unweighted clipped log-MAE `min(|log(c_t / pred)|, 3.0)`, rewarding steady-state variance reduction on settled queries rather than boundary accuracy or rapid shift tracking.
2. **Per-Model Weight Inertia & Dilution:** Updating `(M, K)` weights only at row `m_t` divides update frequency by `~M` across models, while `alpha_share=0.02` continually leaks `1%` weight toward the wrong expert even in pure single-regime streams (`Agg-Equal-Log` suffers `455.7` step hike recovery vs `EWMA-PM 187.9`). On non-dev `PB-1` `{202, 303}` Ridge Mixed, `Agg-FS-PerModel` statistically **loses** to `BiCaR-Shared` (`-0.109 pp`, `3/10` wins, `p=0.0488`), and on `PB-4` Fresh (`n=46`) it wins only `19/46` cells vs `EWMA-PM` (`p=0.9674`).
3. **Rule D Indistinguishability & `9.33x` Step Latency:** `Agg-FS-PerModel` runs at **`0.66435 ms/q`** (`9.33x` slower than `EWMA-PM` `0.07117 ms/q`, `6.08x` slower than `BiCaR-Shared` `0.10923 ms/q`, `2.39x` slower than `Agg-FS-Global` `0.27825 ms/q`), while staying within `0.007–0.04 pp` of `Agg-FS-Global` (`p=0.232–0.695`).

### 3.3 `StaleArmExplorer`: Non-Cut Misallocation Tax & Dev Overfitting
Verified in [exploration.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/exploration.py), [dev_tournament.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/dev_tournament.csv), and [hostile_peer_review.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/hostile_peer_review.md):
1. **Dev Split `101` Non-Cut Misallocation Tax:** Even on dev split `101`, `Agg-FS-BA-Explore` gains `+0.2224 pp` on `Price_Cut` (`n=12`) at the cost of losing on **every non-cut family**: `Combined_Shift` (`-0.6656 pp`), `Price_Hike` (`-0.4625 pp`), `Stationary_ID` (`-0.2583 pp`), `LODO` (`-0.2341 pp`), and `Alternating_Shock` (`-0.1306 pp`), firing `15.5` non-cut probes that burn **`2.50%`** of total budget $B$ (`EWMA-BA-Explore`: `15.2` probes, **`2.30%`** of $B$).
2. **Out-of-Sample Falsification (`PB-1`–`PB-5`):** Dev-tuning `probe_cost_cap: 3.0 -> 12.0` overfit `SP_cut02_rare_claude35`. Out-of-sample, `Agg-FS-PM+Explore` loses to passive `Agg-FS-PerModel` on `PB-1` Ridge Mixed (`-0.130 pp, p=0.0273`), `PB-2` (`-0.116 pp`), `PB-4` (`-0.082 pp`), `4/4` `PB-5` Pareto curves, and `T=5000`; `EWMA-BA-Explore` even has **slower** cut discovery on `PB-4` (`323.0` vs `306.9` steps for passive `EWMA-PM`).

### 3.4 `HistGBR` Predictor-Capacity Attenuation & `PB4A/4C` QA-LODO Null
- On `FusionBench`, upgrading from `Ridge` to `HistGBR` absorbs prompt-length curvature (`%Q` drops `39.59% -> 33.31%`, `%E` rises to `62.36%`), collapsing all calibrators and `TrueC-PD` (`+0.195 pp, p=0.25` NS) to null—except `FB:mbpp` (`0.46x–1.06x` opposite-sign model shifts), where `EWMA-PM` gains `+1.330 pp` while `BiCaR-Shared` loses `-0.177 pp`.
- On fresh `PB4A` (`LLMRouter-QA` LODO) and `PB4C` (`MultiHop` LODO), `TrueC-PD` has `+4.69` to `+5.65 pp` headroom (`PB4A`) and `+1.21` to `+2.46 pp` (`PB4C`), yet ALL prior calibrators score `~0.00 pp` (`Agg-FS-PerModel` `+0.03 pp` Ridge, `-0.25 pp` HGB on `PB4A`) because 8-dim `bicar_ctx` SVD cannot predict QA reasoning/output-token variance (`LogMAE ~0.50–0.52`).

---

## 4. Direct Mapping to Phase I Exploration Priorities

| Root Cause Identified | Targeted Phase I Candidates (Families A–E) |
|---|---|
| Monolithic $\log C$ regression blurs $R^2=0.97$ input tokens with $R^2=0.28–0.32$ output/reasoning tokens; Duan smearing inflates `1.37x–1.89x` | **Family A/D:** `Separate Input/Output Token Prediction` + `GammaGLM`, `TweedieGLM`, `Spline+Ridge`, `HistGBR-Gamma/MAE/Quantile`, `Factorized Token-Tariff Calibration` |
| Heavy-tail outliers (`64%–89%` top-1% SqUSD error) distort L2 predictors & breach ex-ante caps (`1.686x` AutoBench) | **Family A/B/C/E:** `Huber`, `QuantileLinear`, `Online-SGD-Huber`, `SlidingWindow-Median-PM`, `Huber-EWMA`, `Robust-CUSUM`, `ACI-QuantileGuard` |
| `62%–100%` of routing quality loss concentrates on boundary queries (`gap < 0.05`) while calibrators optimize unweighted MAE | **Family E:** `Margin-Weighted Calibration` |
| `Expl-Decoupled` & `Agg-FS-PerModel` bias-variance trade-off between sharp shocks and non-stationary LODO | **Family B/C:** `Adaptive-EWMA`, `CUSUM`, `Page-Hinkley`, `Robust-CUSUM`, `SlidingWindow-Ridge` |
