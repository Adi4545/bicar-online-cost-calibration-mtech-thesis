# Fair 3x3 Factorial, Horizon Scaling, `TariffInformed` & `TrainP99` Evaluation Report (`omega_inf_v4`)

**Role:** `@ctrl-scientist` — Controller Intelligence & 2x3 Factorial Scientist (Div C/F Roles 09–14, 27–30, 33)  
**Source Code:** [horizon_pacing.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/src/controllers/horizon_pacing.py)  
**Experiment Script:** [exp_controller_and_factorial.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/experiments/exp_controller_and_factorial.py)  
**Sealed Evaluation Data:** [factorial_2x3_eval.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/factorial_2x3_eval.csv) (`11,310` rows, `2.32 MB`)  
**Frozen Dev Constants (`split_seed=101`):** `c_horizon = 0.08` (`eta(T) = 0.08 / sqrt(T)`), `eta_fixed_tuned = 0.002`, `anytime = (c=0.12, t0=50.0)`.

---

## 1. Experimental Scope (Strictly Held-Out / Sealed Folds)

After freezing all constants on [controller_horizon_dev.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/controller_horizon_dev.csv), we evaluated the full **3×3 Factorial** (`Controller in {pd_base (0.02), pd_damped (0.005), horizon_sqrt (0.08/sqrt(T))}` × `Calibration in {PD-Base (None), EWMA-PM, BiCaR-Shared}`) plus `pd_fixed_tuned (0.002)`, `anytime_decay (0.12/sqrt(t+50))`, `SignRun-EWMA`, `TrainP99`, `TariffInformed` (ex-ante A1 schedule control), and `[ORACLE: TrueC-PD]` across:

- **Sealed Fresh:** `R2-Bench-RouterArena` (`split_seed=202`, ID + A1 + shocks + 4 LODO domains) & `xRouteBench-MemoryTS` (`split_seed=202`, ID + A1 + shocks + 3 LODO domains).
- **Held-Out Frontier & WinoGrande:** Strictly disjoint `HeldOut25` (`5` A1 historical tariffs on `Frontier`, `WG_ID` / `WG_5x` / `WG_Cut025` at $T \in \{300, 600\}$ on `WinoGrande`) + all `5` unpooled Frontier LODO domains (`mmlupro`, `simpleqa`, `hle`, `arc-agi`, `aime`).
- **Non-Dev `{202, 303}`:** `SPROUT-o3mini` (ID, `RAGBench` LODO, 2 A1 tariffs, `LODO+5x`) & `RouterBench-0shot` (ID, `MBPP` LODO, `LODO+5x`).
- **Horizon Sweep ($T \in \{300, 600, 1000, 3000\}$):** Matched 4-horizon subset (`n=16` scenario-backbones across `R2-Bench`, `Frontier mmlupro`, `SPROUT`, `RouterBench`) plus `xRouteBench` ($T \in \{300, 600, 1000\}$).
- **Tight Budgets (`NoGuard` vs `TrainP99`, `n=60` tight clusters):** `AutoBench Sealed25` ($T=400$), `AutoBench NonDev35` ($\{202,303\}$, $T=400$), `Frontier Tight` (`hle`, $T=800$), and `R2-Bench Tight` ($T=800$).

---

## 2. Full 3×3 Factorial Decomposition (`n = 150` Non-Tight Curves)

### 2.1 Cell Means (Reference: `PD-Base|pd_base`)

| Controller | Calibration | `mean_q` | `mean_br` | `max_br` | `%>1.05` | `std(lam)` | Pareto vs `PD\|base` (`pp`) | `% Saved` | `$/1k` Saved | Pareto vs `EWMA\|base` (`pp`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pd_base (0.02)` | `PD-Base` *(ref)* | 67.248% | 0.9688 | 2.0518 | 6.18% | 2,026.2 | `0.0000` | 0.00% | $0.0000 | -0.1574 |
| `pd_base (0.02)` | `EWMA-PM` | 67.422% | 0.9735 | 2.5675 | 6.23% | 2,260.9 | +0.1574 | +2.31% | +$0.1385 | `0.0000` |
| `pd_base (0.02)` | `BiCaR-Shared` | 67.462% | 0.9713 | 2.1370 | **5.57%** | 1,838.6 | +0.1924 | +1.42% | +$0.0677 | +0.0345 |
| `pd_damped (0.005)` | `PD-Base` | 67.796% | 0.9917 | 2.9204 | 6.69% | 586.9 | +0.4282 | +6.00% | +$0.3551 | +0.2689 |
| `pd_damped (0.005)` | `EWMA-PM` | 67.953% | 0.9920 | 2.9152 | 6.26% | 584.2 | +0.6012 | +10.61% | +$0.3353 | +0.4440 |
| `pd_damped (0.005)` | `BiCaR-Shared` | 68.026% | 0.9920 | 2.7653 | 5.76% | 599.5 | +0.6826 | +10.59% | +$0.3696 | +0.5221 |
| `horizon_sqrt (0.08/√T)` | `PD-Base` | 67.849% | 0.9948 | 2.7651 | 6.24% | 357.1 | +0.4765 | +9.26% | **+$0.4260** | +0.3184 |
| `horizon_sqrt (0.08/√T)` | `EWMA-PM` | 68.048% | 0.9938 | 2.7668 | 5.71% | **354.9** | +0.6936 | **+13.59%** | +$0.4223 | +0.5362 |
| `horizon_sqrt (0.08/√T)` | `BiCaR-Shared` | **68.081%** | 0.9972 | 2.9151 | 6.29% | 432.6 | **+0.7368** | +13.54% | +$0.4024 | **+0.5759** |

*(Note: Rare `max_br > 1.5` spikes in the non-tight pool occur exclusively at tight `bf in {0.05, 0.10}` on `WinoGrande` and `R2_Price_5x`.)*

### 2.2 Orthogonal Main Effects & Interaction (`n = 150` Curves)

- **Controller Main Effect (averaged over all 3 calibrators):**
  - `pd_damped - pd_base`: **`+0.4541 pp`** (`131/150` wins, `95% CI [+0.3777, +0.5338]`, `p_holm_global = 1.72e-18`)
  - `horizon_sqrt - pd_base`: **`+0.5191 pp`** (`134/150` wins, `95% CI [+0.4371, +0.6031]`, `p_holm_global = 7.69e-19`)
  - `horizon_sqrt - pd_damped`: **`+0.0650 pp`** (`106/150` wins, `95% CI [+0.0436, +0.0869]`, `p_holm_global = 8.54e-7`)
- **Calibration Main Effect (averaged over all 3 controllers):**
  - `EWMA-PM - PD-Base`: **`+0.1825 pp`** (`97/150` wins, `95% CI [+0.1127, +0.2558]`, `p_holm_global = 3.54e-5`)
  - `BiCaR-Shared - PD-Base`: **`+0.2357 pp`** (`95/150` wins, `95% CI [+0.0951, +0.4050]`, `p_holm_global = 1.46e-2`)
  - `BiCaR-Shared - EWMA-PM`: `+0.0532 pp` (`65/150` wins, `95% CI [-0.0588, +0.1796]`, `p_holm_global = 0.360` **NS**)
- **Interaction (`Calibration × Controller`):**
  - `EWMA-PM × pd_damped`: `+0.0156 pp` (`65/150`, `p_holm_global = 0.474` **NS**); `EWMA-PM × horizon_sqrt`: `+0.0597 pp` (`60/150`, `p_holm_global = 0.432` **NS**).
  - `BiCaR-Shared × pd_damped`: `+0.0620 pp` (`69/150`, `p_holm_global = 1.000` **NS**); `BiCaR-Shared × horizon_sqrt`: `+0.0679 pp` (`51/150`, `95% CI [-0.0356, +0.1903]`, `p_holm_global = 0.0152`, skewed by `RB:MBPP Ridge`).
- **Core Structural Conclusion:** Controller gain stabilization (`+0.45 to +0.52 pp`) is **`2.2x–2.8x` larger** than cost calibration (`+0.18 to +0.24 pp`). Even **`PD-Base|horizon_sqrt` (`+0.4765 pp`, zero cost calibration)** outperforms `BiCaR-Shared|pd_base` (`+0.1924 pp`) by `+0.2841 pp`!

---

## 3. Head-to-Head Controller & Regime Results (Answering Hostile Challenge #28)

### 3.1 `EWMA-PM` Controller Comparisons (`n = 150` Curves)

| Comparison (`EWMA-PM` fixed) | `n` | Wins | Mean $\Delta$ (`pp`) | 95% Boot CI | `wilcoxon_p` | `p_holm_global` |
|---|---:|---|---:|---|---:|---:|
| `horizon_sqrt(0.08/√T)` vs `pd_base(0.02)` | 150 | **137/150** | **+0.5362** | [+0.4448, +0.6328] | `1.14e-19` | **`3.08e-18`** |
| `pd_fixed_tuned(0.002)` vs `pd_base(0.02)` | 150 | **130/150** | **+0.5260** | [+0.4228, +0.6313] | `4.07e-18` | **`1.02e-16`** |
| `anytime_decay(0.12/√(t+50))` vs `pd_base(0.02)` | 150 | **136/150** | **+0.4603** | [+0.3789, +0.5468] | `5.15e-20` | **`1.49e-18`** |
| `pd_damped(0.005)` vs `pd_base(0.02)` | 150 | **135/150** | **+0.4440** | [+0.3671, +0.5240] | `2.19e-19` | **`5.70e-18`** |
| `horizon_sqrt(0.08/√T)` vs `pd_damped(0.005)` | 150 | **110/150** | **+0.0923** | [+0.0609, +0.1255] | `1.52e-08` | **`3.64e-07`** |
| `pd_fixed_tuned(0.002)` vs `pd_damped(0.005)` | 150 | **103/150** | **+0.0820** | [+0.0338, +0.1276] | `4.67e-06` | **`8.88e-05`** |
| `horizon_sqrt(0.08/√T)` vs `pd_fixed_tuned(0.002)` | 150 | 75/150 | +0.0103 | [-0.0185, +0.0410] | `9.90e-01` | **`1.000` (NS)** |

### 3.2 Regime Breakdown (`Pareto pp` vs `PD-Base|pd_base`)

| Method | `Normal_ID` | `A1_Tariffs` | `LODO_Unseen` | `Mixed_Shocks` | `WinoGrande` |
|---|---:|---:|---:|---:|---:|
| `EWMA-PM\|pd_base(0.02)` | +0.0030 | +0.2017 | +0.1925 | +0.1276 | +0.4120 |
| `EWMA-PM\|pd_damped(0.005)` | +0.4906 | +0.5683 | +0.6175 | +0.9280 | +0.3757 |
| `EWMA-PM\|anytime_decay` | +0.4577 | +0.5246 | +0.6491 | +1.0530 | **+0.4255** |
| `EWMA-PM\|pd_fixed_tuned(0.002)` | **+0.5723** | **+0.6742** | +0.6660 | **+1.2189** | +0.2356 |
| `EWMA-PM\|horizon_sqrt(0.08/√T)` | +0.5721 | +0.6457 | +0.6916 | +1.1989 | +0.3218 |
| `SignRun-EWMA\|horizon_sqrt` | +0.5605 | +0.6420 | +0.7279 | +1.1012 | +0.3422 |
| `BiCaR-Shared\|horizon_sqrt` | +0.5704 | +0.5815 | **+0.9773** | +1.1777 | -0.3503 |

### 3.3 Matched 4-Horizon Scaling (`n = 16` Scenario-Backbones across $T \in \{300, 600, 1000, 3000\}$)

*(Pareto $\Delta$ in `pp` vs `EWMA-PM|pd_base`, with `std(lam)` in parentheses)*:

| Method | $T=300$ | $T=600$ | $T=1000$ | $T=3000$ |
|---|---:|---:|---:|---:|
| `EWMA-PM\|pd_damped(0.005)` | **+0.5488** (`170.6`) | +0.4417 (`135.9`) | +0.4778 (`166.8`) | +0.5520 (`177.8`) |
| `EWMA-PM\|pd_fixed_tuned(0.002)` | +0.4474 (`75.8`) | **+0.5499** (`64.1`) | +0.5910 (`74.8`) | +0.7061 (`61.9`) |
| `EWMA-PM\|horizon_sqrt(0.08/√T)` | +0.5260 (`146.1`) | +0.5319 (`100.7`) | **+0.5991** (`89.5`) | **+0.7608** (`40.6`) |
| `EWMA-PM\|anytime_decay` | +0.4969 (`262.4`) | +0.4010 (`269.2`) | +0.4925 (`193.8`) | +0.6218 (`114.9`) |
| `BiCaR-Shared\|horizon_sqrt` | +0.7021 (`146.4`) | +0.6795 (`95.2`) | +0.7192 (`83.3`) | +0.9134 (`49.1`) |

**Honest Evaluation of `horizon_sqrt(0.08/√T)` vs `pd_fixed(0.002)`:** Overall across `150` curves, `horizon_sqrt` and `pd_fixed(0.002)` are **statistically tied** (`+0.0103 pp`, `75/150` wins, `p = 0.990`). However, on the matched 4-horizon subset, `horizon_sqrt` avoids `pd_fixed(0.002)`'s under-adaptation at $T=300$ (`+0.5260` vs `+0.4474 pp`) and achieves superior asymptotic damping at $T=3000$ (`+0.7608` vs `+0.7061 pp`; `std(lam) = 40.6` vs `61.9`), while beating `v3`'s `pd_damped(0.005)` decisively (`+0.0923 pp`, `110/150` wins, `p_holm_global = 3.64e-7`).

### 3.4 Held-Out `WinoGrande` ($T=600$ and $T=300$) — Honest Negative/Partial Outcome

On held-out `WinoGrande` (`Pareto pp` and `% saved` vs `EWMA-PM|pd_base`):
- **`T = 600`:** `EWMA-PM|pd_damped` (`-0.0974 pp`, `-11.07%` saved), `EWMA-PM|horizon_sqrt` (`-0.0994 pp`, `-19.70%` saved; `std(lam) = 3,040 vs 20,370`, `max_br = 1.0462 vs 1.0794`), and `EWMA-PM|anytime_decay` (`-0.0729 pp`, `-17.28%` saved) **all still trail `EWMA-PM|pd_base` slightly**, while **`EWMA-PM|pd_fixed_tuned(0.002)` worsens the shortfall by 2.5× (`-0.2529 pp`, `-69.62%` saved)**!
- **`T = 300`:** `EWMA-PM|anytime_decay` (`+0.0743 pp`, `+12.71%` saved) and `EWMA-PM|pd_damped` (`+0.0164 pp`) slightly outperform `pd_base`, whereas `horizon_sqrt` (`-0.0902 pp`) and `pd_fixed_tuned` (`-0.1337 pp`) trail.
- **Mechanism:** Because `WinoGrande` has tiny per-query cost (`std(lam) ~ 3k–20k`) and slight `id_val -> id_test` shadow-price drift (`pd_base br = 1.0182`, `pd_damped = 1.0184`, `horizon_sqrt = 1.0005`), freezing `c = 0.08` from heterogeneous dev suites **mitigates `pd_fixed(0.002)`'s severe `-0.2529 pp` loss (`-0.0994 pp`)** and halves `max_br` overruns (`1.0462` vs `1.0794`), yet **does NOT fully eliminate the `WinoGrande T=600` shortfall vs `eta=0.02`**.

### 3.5 Unseen LODO Niche (`BiCaR-Shared` vs `EWMA-PM` vs `SignRun-EWMA`)

Across `n = 58` LODO curves, `BiCaR-Shared|horizon_sqrt` vs `EWMA-PM|horizon_sqrt` is `+0.2786 pp` overall (`29/58` wins, `p_holm_global = 1.0` NS) and `+0.4698 pp` on `ridge_dense` (`15/29` wins, `p_holm_global = 1.0` NS), driven by massive linear-backbone leadership on `RouterBench:MBPP` (`+4.3661 pp` vs `EWMA-PM|pd_base`, vs `+1.1418 pp` for `EWMA-PM|horizon_sqrt`). `SignRun-EWMA|horizon_sqrt` vs `EWMA-PM|horizon_sqrt` is `+0.0370 pp` (`24/58` wins, `p_holm_global = 1.0` NS).

### 3.6 Spend-Confounding Audit (`n = 750` Paired Non-Tight Cells)

- `EWMA-PM|horizon_sqrt` vs `EWMA-PM|pd_base`: `mean_dq = +0.6264 pp`, `mean_dbr = +0.0203`, **Spearman $\rho = +0.0331$ (`p = 0.3653` NS)**.
- `EWMA-PM|pd_fixed_tuned` vs `EWMA-PM|pd_base`: `mean_dq = +0.6129 pp`, `mean_dbr = +0.0212`, **Spearman $\rho = +0.0310$ (`p = 0.3965` NS)**.
- `EWMA-PM|pd_damped` vs `EWMA-PM|pd_base`: `mean_dq = +0.5313 pp`, `mean_dbr = +0.0184`, **Spearman $\rho = -0.0175$ (`p = 0.6318` NS)**.
- `BiCaR-Shared|horizon_sqrt` vs `PD-Base|pd_base`: `mean_dq = +0.8334 pp`, `mean_dbr = +0.0285`, **Spearman $\rho = -0.0508$ (`p = 0.1648` NS)**.

---

## 4. `A1` Historical Tariffs & `TariffInformed` Ex-Ante Baseline (`n = 24` Curves)

| Method (`A1` Historical Tariffs, `n = 24`) | `post_q` | `std(lam)` | Pareto vs `EWMA\|base` (`pp`) | `% Saved` | `$/1k` Saved |
|---|---:|---:|---:|---:|---:|
| `[ORACLE: TrueC-PD]\|horizon_sqrt` *(clairvoyant)* | **0.7268** | 28.96 | **+1.4862** | **+42.73%** | **+$2.7731** |
| **`TariffInformed\|horizon_sqrt`** *(ex-ante tariff)* | **0.7180** | 42.47 | **+0.5472** | **+15.68%** | **+$0.6238** |
| `[ORACLE: TrueC-PD]\|pd_base` *(clairvoyant)* | 0.7176 | 208.53 | +0.5344 | +15.44% | +$0.8461 |
| `EWMA-PM\|pd_fixed_tuned(0.002)` | 0.7167 | **35.03** | +0.4723 | +12.90% | +$0.4379 |
| **`EWMA-PM\|horizon_sqrt`** *(0%-label blind)* | 0.7166 | 43.71 | **+0.4435** | **+12.04%** | **+$0.3836** |
| `SignRun-EWMA\|horizon_sqrt` | 0.7165 | 43.47 | +0.4400 | +11.82% | +$0.3643 |
| `TariffInformed\|pd_damped` | 0.7171 | 70.33 | +0.4280 | +11.67% | +$0.3775 |
| `EWMA-PM\|pd_damped` | 0.7159 | 67.88 | +0.3668 | +9.09% | +$0.2190 |
| `EWMA-PM\|pd_base` *(ref)* | 0.7126 | 237.84 | 0.0000 | 0.00% | $0.0000 |
| `PD-Base\|pd_base` | 0.7104 | 239.24 | -0.2017 | -6.31% | -$0.1983 |

- **`TariffInformed|horizon_sqrt` vs blind `EWMA-PM|horizon_sqrt`:** **`+0.1036 pp`** (`17/24` wins, `95% CI [+0.0508, +0.1596]`, `p_holm_global = 0.0135`).
- **`[ORACLE: TrueC-PD]|horizon_sqrt` vs `TariffInformed|horizon_sqrt`:** **`+0.9390 pp`** (`23/24` wins, `95% CI [+0.7136, +1.1774]`, `p_holm_global = 7.51e-6`).
- **Interpretation:** Even with exact ex-ante knowledge of every historical API tariff schedule step (`TariffInformed`), **`~90%` (`+0.939 / +1.043 pp`)** of the remaining `A1` cost-oracle gap is driven by **unpredictable per-query output token variation (`out_tok_true`)**, not delayed detection of the tariff transition!

---

## 5. Tight-Budget Safety & `TrainP99` Evaluation (`n = 60` Tight Clusters)

| Suite / Pooled (`n = 60`) | Method | `mean_q` | `mean_br` | `mean max_br` / `worst` | `%>1.05` | `fb_rate` |
|---|---|---:|---:|---:|---:|---:|
| **Pooled Tight (`n=60`)** | `EWMA-PM\|pd_base` | 0.7875 | 0.9378 | 1.0365 / 2.0888 | 11.00% | 0.0276 |
| **Pooled Tight (`n=60`)** | `EWMA-PM\|pd_base+TrainP99` | 0.7880 | 0.9222 | 0.9926 / 1.6314 | 7.33% | 0.0198 |
| **Pooled Tight (`n=60`)** | `EWMA-PM\|pd_damped` | 0.7933 | 0.9570 | 1.0480 / 2.1352 | 9.00% | 0.0238 |
| **Pooled Tight (`n=60`)** | `EWMA-PM\|pd_damped+TrainP99` | 0.7933 | 0.9464 | 1.0229 / 2.1352 | 6.67% | 0.0206 |
| **Pooled Tight (`n=60`)** | `EWMA-PM\|horizon_sqrt` | 0.7940 | 0.9488 | 0.9973 / 1.5792 | 7.67% | 0.0190 |
| **Pooled Tight (`n=60`)** | **`EWMA-PM\|horizon_sqrt+TrainP99`** | 0.7940 | 0.9414 | **0.9828** / 1.5792 | **5.00%** | 0.0156 |
| **Pooled Tight (`n=60`)** | `SignRun-EWMA\|horizon_sqrt+TrainP99` | 0.7940 | 0.9407 | 0.9839 / 1.5792 | **4.33%** | 0.0156 |
| **Pooled Tight (`n=60`)** | `EWMA-PM\|pd_fixed_tuned+TrainP99` | **0.7955** | 0.9525 | 0.9967 / 1.6677 | 6.00% | 0.0176 |
| `AutoBench_Sealed25` | `EWMA-PM\|horizon_sqrt+TrainP99` | 0.9337 | 0.8344 | **1.0083** | **0.00%** | 0.0021 |
| `AutoBench_Sealed25` | `EWMA-PM\|pd_fixed_tuned+TrainP99` | **0.9350** | 0.8514 | 1.0123 | **0.00%** | 0.0017 |
| `AutoBench_NonDev35` | `EWMA-PM\|horizon_sqrt+TrainP99` | 0.9346 | 0.9138 | 1.0516 | 0.83% | 0.0032 |
| `AutoBench_NonDev35` | `SignRun-EWMA\|horizon_sqrt+TrainP99` | 0.9345 | 0.9120 | **1.0421** | **0.00%** | 0.0045 |
| `AutoBench_NonDev35` | `EWMA-PM\|pd_fixed_tuned+TrainP99` | **0.9359** | 0.9264 | **1.0362** | **0.00%** | 0.0062 |
| `Frontier_Tight` | `EWMA-PM\|horizon_sqrt+TrainP99` | 0.4750 | 1.0166 | **1.1217** *(vs `pd_damped+P99` 2.1352)* | 11.67% | 0.0306 |
| `R2Bench_Tight` | `EWMA-PM\|horizon_sqrt+TrainP99` | 0.6922 | 1.0282 | 1.5792 *(vs `pd_base+P99` 1.6314)* | 11.67% | 0.0392 |

- **Clustered `max_br` Holm Tests (`n = 60`):**
  - `EWMA-PM|horizon_sqrt+TrainP99` vs `EWMA-PM|horizon_sqrt`: **`-0.0145`** (`25/60` strict wins, `95% CI [-0.0252, -0.0066]`, `p_holm_global = 2.90e-3`).
  - `EWMA-PM|pd_damped+TrainP99` vs `NoGuard`: **`-0.0251`** (`p_holm_global = 0.0126`).
  - `EWMA-PM|pd_fixed_tuned+TrainP99` vs `NoGuard`: **`-0.0053`** (`p_holm_global = 0.0135`).
  - `EWMA-PM|horizon_sqrt+TrainP99` vs `EWMA-PM|pd_base+TrainP99`: `-0.0098` (`21/60`, `p_holm_global = 1.000` NS — **eliminates `v3`'s `+0.0136` safety penalty** while raising `mean_q` by `+0.60 pp`!).
- **Proposition 5 Boundary Confirmed:** Even with `TrainP99`, `Frontier_Tight` (`1.1217x–2.1352x`) and `R2Bench_Tight` (`1.4585x–1.6677x`) still suffer post-call budget violations under extreme tail queries (`bf <= 0.15`).
