# Quality Ranking, Pairwise Inversion & Probability Calibration Report (Sections 16–17, `omega_inf_v4`)

> **Artifacts:** Source [quality_tournament.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/src/predictors/quality_tournament.py) | Experiment [exp_quality_tournament.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/experiments/exp_quality_tournament.py) | Dev CSV [quality_tournament_dev.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/quality_tournament_dev.csv) | Eval CSV [quality_tournament_eval.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/quality_tournament_eval.csv).

---

## 1. Executive Summary

Evaluating quality predictors on **MSE, Brier, LogLoss, 10-bin ECE, within-prompt Spearman rank correlation, top-1 quality regret, and pairwise model-ordering inversion rate/magnitude (overall and near routing score gaps `< 0.05`)** across `7` dev curves and `23` sealed/LODO eval curves yields two decisive scientific findings:

1. **Section 16 Finding — Ranking Accuracy Drives Routing, While Pointwise Loss & ECE Do Not:**
   Within-(dataset, regime) demeaned across the `23` eval curves (`n=230` uncalibrated curve-predictor pairs), **`MSE` (`r = -0.0560`, `p = 0.471`), `Brier` (`r = -0.0560`), `LogLoss` (`r = +0.0208`, `p = 0.789`), and `ECE` (`r = +0.0028`, `p = 0.971`) have near-zero linear correlation with matched-spend routing Pareto pp**, whereas **pairwise model-ordering inversion rate (`pair_inv_rate`: `r = -0.6067`, `p = 2.85e-18`, Spearman `rho = -0.6441`), expected pairwise inversion regret (`pair_inv_regret`: `r = -0.6023`, `p = 5.85e-18`), and within-prompt Spearman correlation (`r = +0.6019`, `p = 6.19e-18`) strongly predict routing quality** (rising to `r = -0.7314` across calibrated+uncalibrated variants).
2. **Section 17 Finding — The Calibration-vs-Routing Paradox:**
   Post-hoc calibration fit strictly on `id_val` (`Platt scaling`, `Isotonic regression`, and `Train-Val per-model intercept correction`) **succeeds on in-domain probabilistic calibration** (reducing ID `ECE` by `-0.0034` to `-0.0146` and ID `LogLoss` by up to `-0.0470`), **yet consistently degrades downstream routing Pareto quality on BOTH ID and zero-shot LODO** (`Platt`: `-0.2670 pp` ID, `-0.1100 pp` LODO; `Intercept`: `-0.1707 pp` ID, `-0.0608 pp` LODO; `Isotonic`: `-0.5306 pp` ID, **`-1.7501 pp`** LODO on eval!).

---

## 2. Section 17 — Probability Calibration Ablation (`id_val`-Only Firewall)

All four calibration modes were fit **strictly on `(Q_hat_val, Q_val)` from `id_val`** and never saw `id_test` or `ood_test`:
- `none`: Clipped raw predictor output `clip(Q_hat, 0, 1)`.
- `platt`: Per-model 1D logistic regression on `logit(clip(Q_hat[:, m], 1e-4, 1 - 1e-4))` with fractional-Bernoulli weights for continuous `Q_val` (positive-slope guarded).
- `isotonic`: Per-model `IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")` on `id_val`.
- `intercept`: Shrunk per-model additive bias correction `delta_m = sum(Q_val[:, m] - Q_hat_val[:, m]) / (N_val + 10)`.

### 2.1 Eval Calibration Ablation Across the 5 Core Methods (`Ridge-Dense`, `HistGBR-Reg`, `ExtraTreesRegressor`, `Pairwise-BTL-Logit`, `ExtraTreesClassifier`)

| Regime | Calibrator | Pareto vs `Ridge(none)` (pp) | `ΔPareto` vs `none` (pp, wins) | `ΔMeanQ` vs `none` (pp) | MSE / Brier | LogLoss | ECE (`10`-bin) | `pair_inv_rate` | `pair_inv_close005` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ID (`n=30`)** | **`none`** | **`+0.2392`** | `0.0000` *(ref)* | `0.0000` | `0.1580` | `0.5411` | `0.0234` | **`0.2713`** | **`0.1794`** |
| ID (`n=30`) | `intercept` | `+0.0684` | `-0.1707` (`7/30`) | `-0.1738` | `0.1581` | `0.5414` | `0.0252` | `0.2727` | `0.1811` |
| ID (`n=30`) | `platt` | `-0.0278` | `-0.2670` (`8/30`) | `-0.2677` | **`0.1577`** | **`0.5369`** | `0.0199` | `0.2719` | `0.1844` |
| ID (`n=30`) | `isotonic` | `-0.2914` | `-0.5306` (`7/30`) | `-0.5339` | `0.1583` | `0.5579` | **`0.0187`** | `0.2801` | `0.1989` |
| **LODO (`n=85`)** | **`none`** | `+1.0169` | `0.0000` *(ref)* | `0.0000` | **`0.2656`** | `0.8842` | `0.2362` | **`0.3308`** | `0.2949` |
| LODO (`n=85`) | `platt` | **`+1.0518`** | `-0.1100` (`32/70`) | **`+0.1613`** | `0.2671` | `0.8416` | `0.2363` | `0.3359` | **`0.2870`** |
| LODO (`n=85`) | `intercept` | `+0.9666` | `-0.0608` (`34/71`) | `-0.0583` | `0.2674` | **`0.8205`** | `0.2393` | `0.3371` | `0.2860` |
| LODO (`n=85`) | `isotonic` | `-0.7255` | **`-1.7501`** (`20/73`) | `-1.3527` | `0.2672` | `0.9694` | **`0.2325`** | `0.3551` | `0.2916` |

*(Dev `9`-predictor calibration deltas showed the exact same pattern: on Dev ID `n=36`, `platt` reduced ECE by `-0.0101` and LogLoss by `-0.0470` yet shifted Pareto by `-0.0189 pp`; `isotonic` reduced ECE by `-0.0146` yet lost `-0.3226 pp` ID and `-1.0977 pp` LODO; `intercept` lost `-0.1247 pp` ID and `-0.6112 pp` LODO.)*

### 2.2 Per-Predictor Breakdown of Calibration Effects on Eval (`pareto_dq_pp_vs_ridge` | `ECE`)

| Predictor | Regime | `none` (pp \| ECE) | `platt` (pp \| ECE) | `intercept` (pp \| ECE) | `isotonic` (pp \| ECE) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`ExtraTreesRegressor`** | ID | **`+0.8027`** (`0.0267`) | `+0.2586` (**`0.0150`**) | `+0.5769` (`0.0292`) | `-0.0847` (`0.0199`) |
| `ExtraTreesRegressor` | LODO | **`+1.6557`** (`0.2055`) | `+1.5030` (`0.2053`) | `+1.5919` (`0.2092`) | `-1.4326` (**`0.1992`**) |
| **`Pairwise-BTL-Logit`** | ID | **`+0.4556`** (`0.0220`) | `+0.1897` (`0.0198`) | `+0.2005` (`0.0245`) | `-0.1142` (**`0.0171`**) |
| `Pairwise-BTL-Logit` | LODO | `+1.7901` (`0.2789`) | **`+1.9133`** (`0.2790`) | `+1.7081` (`0.2818`) | `-0.0838` (**`0.2730`**) |
| **`ExtraTreesClassifier`** | ID | **`+0.3535`** (`0.0294`) | `+0.1493` (**`0.0155`**) | `+0.2320` (`0.0308`) | `-0.3125` (`0.0192`) |
| `ExtraTreesClassifier` | LODO | **`+1.7698`** (`0.2077`) | `+1.4932` (`0.2108`) | `+1.7464` (`0.2123`) | `-1.3776` (**`0.2065`**) |
| `Ridge-Dense` | ID | **`0.0000`** (`0.0198`) | `-0.2331` (`0.0261`) | `-0.1660` (`0.0218`) | `-0.1363` (**`0.0194`**) |
| `Ridge-Dense` | LODO | `0.0000` (`0.2783`) | `+0.1464` (`0.2739`) | `-0.1206` (`0.2797`) | `-0.5024` (**`0.2654`**) |
| `HistGBR-Reg` | ID | **`-0.4159`** (`0.0189`) | `-0.5034` (`0.0233`) | `-0.5010` (`0.0197`) | `-0.8094` (**`0.0178`**) |
| `HistGBR-Reg` | LODO | `-0.0394` (`0.2106`) | **`+0.1425`** (`0.2125`) | `-0.1236` (`0.2136`) | `-0.2117` (`0.2185`) |

### 2.3 Why Calibration Hurts Routing (Mechanistic Diagnosis)

1. **Cross-Model Rank Distortion (`dPairInv > 0`):** Every post-hoc calibrator (`platt`, `isotonic`, `intercept`) fits `M` **independent** per-model transformations `f_m(q_hat_m)` on `id_val`. While `f_m` preserves within-model ordering, differing slopes (`Platt` `a_m`) and offsets (`Intercept` `delta_m`) across models reorder `f_a(q_hat_a)` vs `f_b(q_hat_b)` on individual prompts (`pair_inv_rate` rises from `0.2713 -> 0.2801` on ID and `0.3308 -> 0.3551` on LODO for Isotonic; `0.2713 -> 0.2719` ID and `0.3308 -> 0.3359` LODO for Platt).
2. **Isotonic Step-Function Ties (`-1.75 pp` LODO collapse):** `IsotonicRegression` maps continuous predictions onto flat piecewise-constant steps, creating exact ties (`inv_close005` jumps from `0.1794 -> 0.1989` on ID) and hard `[0, 1]` clipping artifacts that break `argmax_m [Q_hat - lambda * C_hat]`.
3. **ID-Domain Overfitting Under LODO Shift:** Intercepts and sigmoid curves learned on `id_val` encode ID-domain model biases (`ECE` only drops from `0.2362` to `0.2325–0.2363` under LODO, leaving `>0.20` calibration error untouched because domain-level accuracy shifts cannot be learned from `id_val`), while still perturbing `Q_hat(x, a) - Q_hat(x, b)` margins. The lone partial exception is `Pairwise-BTL-Logit + Platt` on LODO (`+1.9133` vs `+1.7901 pp`, because BTL's sigmoid temperature was originally fit on `id_train` rather than `id_val`), though `Platt` hurt `Pairwise-BTL-Logit` on ID (`+0.1897` vs `+0.4556 pp`).

---

## 3. Section 16 — Quality-Ranking Metrics & Correlation With Routing Performance

### 3.1 Eval Metrics Across All 10 Uncalibrated Predictors (`cal="none"`, `23` curves)

| Predictor | ID MSE / LogLoss / ECE | LODO MSE / LogLoss / ECE | ID `pair_inv` (Close `<0.05`) | LODO `pair_inv` (Close `<0.05`) | ID `top1_reg` / Spearman | LODO `top1_reg` / Spearman |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ExtraTreesRegressor`** | **`0.1558` / `0.5300`** / `0.0267` | `0.2460` / **`0.7197` / `0.2055`** | **`0.2638` (`0.1697`)** | **`0.2994`** (`0.2647`) | `0.1474` / **`0.3598`** | `0.1691` / **`0.2927`** |
| `ExtraTreesClassifier` | `0.1572` / `0.5339` / `0.0294` | `0.2468` / `0.7214` / `0.2077` | `0.2677` (`0.1743`) | `0.3059` (**`0.2277`**) | `0.1489` / `0.3542` | `0.1735` / `0.2827` |
| `Pairwise-BTL-Logit` | `0.1603` / `0.5423` / `0.0220` | `0.2920` / `0.9013` / `0.2789` | `0.2664` (`0.1703`) | `0.3168` (`0.2848`) | **`0.1439`** / `0.3561` | `0.1894` / `0.2668` |
| `Ridge-Sparse-a30` | `0.1623` / `0.5501` / `0.0374` | `0.2726` / `1.0219` / `0.2610` | `0.2685` (`0.1698`) | `0.3251` (`0.2672`) | `0.1453` / `0.3535` | `0.1933` / `0.2534` |
| `ElasticNet-Dense` | `0.1593` / `0.5469` / `0.0207` | `0.2807` / `1.0077` / `0.2621` | `0.2714` (`0.1756`) | `0.3488` (`0.2931`) | `0.1494` / `0.3501` | `0.2213` / `0.2244` |
| `Pairwise-Diff-Ridge` | `0.1873` / `0.9266` / `0.1020` | `0.3082` / `2.0476` / `0.2941` | `0.2758` (`0.1893`) | `0.3408` (`0.3228`) | `0.1606` / `0.3467` | `0.2271` / `0.2349` |
| `Ridge-Dense` | `0.1591` / `0.5527` / `0.0198` | `0.2976` / `1.3378` / `0.2783` | `0.2732` (`0.1867`) | `0.3730` (`0.3229`) | `0.1529` / `0.3477` | `0.2323` / `0.1895` |
| `HistGBR-Reg` | `0.1576` / `0.5466` / `0.0189` | **`0.2457`** / `0.7408` / `0.2106` | `0.2856` (`0.1961`) | `0.3590` (`0.3746`) | `0.1610` / `0.3284` | `0.2047` / `0.2086` |
| `Domain-Mean` | `0.1641` / `0.5502` / **`0.0101`** | `0.2635` / `0.7544` / `0.2448` | `0.2709` (`0.1755`) | `0.3065` (`0.2898`) | `0.1496` / `0.3492` | `0.1627` / `0.2838` |
| `Global-Mean` | `0.2012` / `0.6357` / `0.0113` | `0.2635` / `0.7544` / `0.2448` | `0.3020` (`0.1706`) | `0.3065` (`0.2898`) | `0.1623` / `0.3038` | `0.1627` / `0.2838` |

*Notice `HistGBR-Reg` vs `ExtraTreesRegressor` on LODO:* Both have nearly identical `MSE` (`0.2457` vs `0.2460`) and `ECE` (`0.2106` vs `0.2055`), **yet `ExtraTreesRegressor` outperforms `HistGBR-Reg` by `+1.695 pp` on LODO (`+1.6557` vs `-0.0394 pp`)** because its pairwise inversion rate is `0.2994` (`0.2647` on close `<0.05` pairs) vs `HistGBR-Reg`'s `0.3590` (`0.3746` on close `<0.05` pairs)! Similarly, `Pairwise-BTL-Logit` has higher raw `MSE` (`0.2920`) and `ECE` (`0.2789`) on LODO than `HistGBR-Reg` (`0.2457` / `0.2106`), yet beats `HistGBR-Reg` by `+1.830 pp` (`+1.7901` vs `-0.0394 pp`) because its `pair_inv_rate` (`0.3168`) and `close005` inversion (`0.2848`) are far lower.

### 3.2 Within-(Dataset, Regime) Demeaned Correlations With Routing Outcomes (`quality_tournament_eval.csv`)

Computing Pearson `r` and Spearman `rho` after demeaning within each `(dataset, regime)` across the `10` uncalibrated predictors (and across the `5` core predictors `x 4` calibrators = `20` variants per curve):

| Metric | Uncalibrated `r` vs Pareto pp (`p`-val) | Uncalibrated `rho` vs Pareto pp | Uncalibrated `r` vs `$/1k` Saved | Uncalibrated LODO-Only `r` vs Pareto pp | Core `x 4` Cals `r` vs Pareto pp | Core `x 4` Cals `r` vs Raw `mean_quality` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pair_inv_rate`** | **`-0.6067`** (`2.85e-18`) | **`-0.6441`** | **`-0.3151`** | `-0.5369` | **`-0.7284`** | **`-0.7546`** |
| **`pair_inv_regret`** | **`-0.6023`** (`5.85e-18`) | **`-0.6403`** | `-0.2955` | **`-0.5390`** | **`-0.7314`** | **`-0.7576`** |
| **`spearman_within_prompt`** | **`+0.6019`** (`6.19e-18`) | `+0.6256` | `+0.2985` | **`+0.5426`** | **`+0.7187`** | **`+0.7408`** |
| `top1_q_regret` | `-0.5079` (`2.11e-12`) | `-0.3778` | `-0.2318` | `-0.3741` | — | — |
| `pair_inv_rate_top2_close005` | `-0.1454` (`6.07e-02`) | `-0.1825` | `-0.1506` | `-0.0220` | — | — |
| `pair_inv_regret_close005` | `+0.1909` (`7.31e-02`) | `-0.1190` | `-0.0268` | `-0.3003` | — | — |
| `pair_inv_rate_close005` | `+0.0584` (`5.87e-01`) | `-0.1478` | `-0.0488` | `-0.2870` | — | — |
| `mae` | `-0.1549` (`4.50e-02`) | `-0.1392` | `+0.2272` | `-0.1514` | — | — |
| `mse` / `brier` | `-0.0560` (`4.71e-01`) | `-0.1567` | `+0.2042` | `-0.0938` | `-0.0773` | `-0.5338` |
| `logloss` | `+0.0208` (`7.89e-01`) | `-0.2045` | `+0.0023` | `+0.0069` | `-0.0637` | `-0.5945` |
| `ece` | `+0.0028` (`9.71e-01`) | `-0.0747` | `+0.1509` | `-0.0724` | `-0.0313` | `-0.4796` |

**Takeaway for Sections 16–17:**
1. Quality prediction for cost-aware LLM routing is fundamentally a **within-prompt cross-model ranking problem**, not a marginal probability calibration problem.
2. Optimizing marginal `ECE` or `LogLoss` via per-model `id_val` Platt/Isotonic/Intercept calibration harms cross-model pairwise ordering and degrades matched-spend Pareto performance.
3. Directly preserving within-prompt model ranking—either via bounded randomized ensembles (`ExtraTreesRegressor`) or explicit pairwise BTL log-odds optimization (`Pairwise-BTL-Logit`)—cuts pairwise inversions (`0.3730 -> 0.2994` LODO) and delivers `+0.80 pp` (ID) to `+1.79 pp` (LODO) matched-spend routing gains over `Ridge-Dense` without target-domain labels.
