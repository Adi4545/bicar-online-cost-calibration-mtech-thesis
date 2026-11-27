# Negative Findings & Falsification Report — Project Omega Absolute $\infty$ (`omega_inf_v2`)

**Auditor:** Hostile Scientific Peer Reviewer & Gate Auditor (Division H, Roles 58 & 60)  
**Date:** `2026-11-26`  
**Policy:** Zero silent suppression. Every eliminated dev candidate (`30` candidates across `5,946` quarantined dev runs on `split_seed=101` + `AutoBench Dev25`), every out-of-sample non-dev/sealed falsification (`EV-1`–`EV-5`), and every preserved historical failure mode is permanently recorded here with observed metrics.

---

## 1. Dev Tournament Eliminations (`Stage 1`–`Stage 3`, Quarantined Dev Only)

Sources: [frozen_protocol_v2.json](file:///Users/adityasharma/Downloads/my%20mtech thesis/omega_absolute/omega_inf_v2/config/frozen_protocol_v2.json), [candidate_search_history.json](file:///Users/adityasharma/Downloads/my%20mtech thesis/omega_absolute/omega_inf_v2/config/candidate_search_history.json), [dev_tournament_summary.md](file:///Users/adityasharma/Downloads/my%20mtech thesis/omega_absolute/omega_inf_v2/reports/dev_tournament_summary.md), and [dev_stage3b_tight_tails.csv](file:///Users/adityasharma/Downloads/my%20mtech thesis/omega_absolute/omega_inf_v2/results/dev_stage3b_tight_tails.csv).

### 1.1 Stage 1 — Eliminated Offline Cost Predictors (`15` Eliminated vs `Ridge-Dense`, `1,224` Runs)

| Candidate | Runs | `dq_all` vs `Ridge-Dense` (pp) | `dq_pd` vs `Ridge-Dense` (pp) | `LogMAE` (vs `0.4737`) | `max_br` | `fit_sec` (vs `0.044s`) | Primary Elimination Reason |
|---|---:|---:|---:|---:|---:|---:|---|
| `ElasticNet-Sparse` | 54 | `-0.1366` | `-0.3047` | `0.5169` | `1.0159` | `464.16s` | Catastrophic fit time (`>10,000x` slower) and negative routing quality |
| `Lasso-Sparse` | 54 | `-0.1502` | `-0.2669` | `0.5214` | `1.0155` | `581.27s` | Catastrophic fit time (`>13,000x` slower) and negative routing quality |
| `Huber-Dense` | 63 | `-0.0974` | `-0.2026` | `0.5236` | `1.0150` | `7.08s` | Degrades quality (`-0.614 pp` `RB:MBPP` `PD-Base`) and `LogMAE` (`0.524` vs `0.474`) |
| `ElasticNet-Dense` | 63 | `-0.0035` | `+0.0150` | `0.4810` | `1.0070` | `5.78s` | Slightly negative overall at `133x` slower fit than `Ridge-Dense` |
| `Lasso-Dense` | 63 | `-0.0214` | `-0.0199` | `0.4840` | `1.0069` | `5.05s` | Negative overall and worse `LogMAE` (`0.484` vs `0.474`) |
| `TweedieGLM-Dense` | 63 | `-0.1553` | `-0.1248` | `0.5520` | `1.0090` | `0.14s` | Degrades both quality (`-0.155 pp`) and `LogMAE` (`0.552`) |
| `Quantile-Dense-50` | 63 | `-0.0886` | `-0.0759` | `0.4684` | `1.0176` | `11.48s` | Hurts overall quality (`-0.647 pp` on `RB:MBPP`) despite lower `SPROUT` `LogMAE` (`0.432`) |
| `Quantile-Dense-80` | 63 | `-0.1770` | `-0.3351` | `0.5384` | `1.0187` | `10.69s` | Degrades overall quality and `AutoBench-Dev25` (`-0.164 pp` `PD-Base`) |
| `MLP-Log` | 63 | `+0.2549` | `+0.3367` | `0.6523` | `1.0035` | `16.40s` | Catastrophic small-sample collapse on `AutoBench-Dev25` (`-0.808 pp` `PD-Base`, `LogMAE 2.596`) |
| `ExtraTrees-Log` | 63 | `+0.1130` | `+0.1581` | `0.3984` | `1.0081` | `3.09s` | Dominated by `HistGBR-Gamma` (`+0.259 pp`) / `HistGBR-LogSq` (`+0.276 pp`) |
| `RandomForest-Log` | 63 | `+0.2117` | `+0.3208` | `0.3622` | `1.0064` | `9.45s` | Dominated by `HistGBR-Gamma/LogSq` at `9.45s` fit |
| `HistGBR-LogMAE` | 63 | `+0.1236` | `+0.1919` | `0.3294` | `1.0033` | `13.10s` | Lowest `SPROUT` `LogMAE` (`0.378`) yet weaker routing (`+0.124` vs `+0.276 pp` `LogSq`) |
| `HistGBR-LogQ80` | 63 | `+0.1848` | `+0.0026` | `0.4230` | `1.0035` | `12.85s` | Hurts `AutoBench-Dev25` tight Pareto (`-0.053 pp` `hgb`) and raises `max_br` (`1.0243` vs `0.9678`) |
| `Factorized-Token-HGB` | 27 | `-0.0404` | `+0.1183` | `0.4528` | `1.0063` | `19.53s` | Marginally negative overall (`-0.040 pp`) at `19.5s` fit (`Token-Ridge` `0.06s` kept as `FTTC` frontend) |
| *(Note: `Ridge-Sparse`)* | 54 | `+0.0323` | `+0.0500` | `0.3741` | `1.0091` | `4.58s` | Not promoted to `EV1A` (ruled out by `< +0.05 pp` Rule D / `105x` slower fit vs `Ridge-Dense`) |

### 1.2 Stage 2 — Eliminated Online Calibrators (`11` Eliminated vs `EWMA-PM` / `BiCaR-Shared`, `2,990` Runs)

| Candidate | Runs | `dq` vs `PD-Base` (pp) | `dq` vs `EWMA-PM` (pp) | `dq` vs `BiCaR-Shared` (pp) | `RecSteps` | `LogMAE` | `max_br` | Primary Elimination Reason |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Online-PA` | 130 | `-0.3474` | `-0.5608` | `-0.4424` | `322.2` | `0.5582` | `1.0596` | Deadzone `eps=0.10` leaves bias uncalibrated (`51/130` vs `EWMA-PM`) |
| `NLMS` | 130 | `+0.0398` | `-0.1735` | `-0.0551` | `318.6` | `0.4286` | `1.0570` | Trails `BiCaR-Shared` on LODO/Combined (`48/130` wins) |
| `SlidingWindow-Ridge` | 130 | `-0.0220` | `-0.2353` | `-0.1170` | `311.5` | `0.4345` | `1.0578` | Trails `BiCaR-Shared` and hurts `Ridge` price hikes (`-0.760 pp`) |
| `SlidingWindow-Median-PM` | 130 | `+0.1820` | `-0.0313` | `+0.0870` | `100.6` | `0.4048` | `1.1197` | Fails on `HGB` (`-0.127 pp` vs `EWMA-PM`) and raises `max_br` to `1.120` |
| `Online-SGD-Sq` | 130 | `+0.1987` | `-0.0146` | `+0.1037` | `102.5` | `0.4082` | `1.0670` | Trails `Adaptive-EWMA-PM` and hurts stationary/cut stability |
| `Online-SGD-Huber` | 130 | `+0.1585` | `-0.0548` | `+0.0635` | `109.6` | `0.4083` | `1.0716` | Hurts both LODO and `Price_Cut` vs `EWMA-PM` |
| `CUSUM-EWMA-PM` | 130 | `+0.1925` | `-0.0209` | `+0.0975` | `132.6` | `0.4295` | `1.0801` | Trails `EWMA-PM` overall with noisier `LogMAE` (`0.429` vs `0.408`) |
| `PageHinkley-EWMA-PM` | 130 | `+0.1919` | `-0.0215` | `+0.0969` | `105.8` | `0.4195` | `1.0799` | Slightly worse than `EWMA-PM` overall (`60/130` wins) |
| `Huber-EWMA-PM` | 130 | `+0.1937` | `-0.0196` | `+0.0987` | `134.9` | `0.4063` | `1.1176` | Throttles shock recovery (`134.9` steps), raises `max_br` (`1.118`) |
| `Robust-CUSUM-EWMA` | 130 | `+0.0907` | `-0.1226` | `-0.0042` | `130.0` | `0.4219` | `1.0646` | Hurts `Ridge` price hikes (`-0.546 pp` vs `PD-Base`) |
| `MarginWeighted-BiCaR` | 130 | `+0.0440` | `-0.1694` | `-0.0510` | `316.6` | `0.4199` | `1.1233` | Falsified: strictly loses to unweighted `BiCaR-Shared` (`42/130` wins) |
| `MarginWeighted-EWMA` | 130 | `+0.2433` | `+0.0300` | `+0.1484` | `130.4` | `0.4086` | `1.0568` | Eliminated due to severe `HGB` LODO regression (`-0.119 pp` vs `PD-Base`, `-0.335 pp` vs `EWMA-PM`; `Ridge` LODO `-0.278 pp` vs `PD-Base`) under bandit selection bias |

*(Note: `frozen_protocol_v2.json` lists `30` eliminated dev candidates in total: `14` Stage 1 + `12` Stage 2 + `2` Stage 3A + `2` Stage 3B = `30`; `MarginWeighted-EWMA` was explicitly eliminated for LODO regression under bandit selection bias despite `+0.030 pp` average on dev.)*

### 1.3 Stage 3A & 3B — Eliminated Token-Tariff & Risk-Guard Dev Candidates (`4` Eliminated, `1,732` Runs)

| Candidate | Stage / Scope | Observed Metrics | Primary Elimination Reason |
|---|---|---|---|
| `FTTC-Receipt-CUSUM` | Stage 3A (`n=36`) | `mean_post_q = 0.8438` (`-0.0559 pp` vs `Receipt-IO`, `-0.0748 pp` vs `EWMA-PM`, `14/36` wins) | Trails `FTTC-Receipt-PM` (`0.8481`) and `FTTC-Receipt-Shared` (`0.8484`) |
| `FTTC-Receipt-SignRun` | Stage 3A (`n=36`) | `mean_post_q = 0.8473` (`+0.2908 pp` vs `Receipt-IO`, `14.75` rec steps) | Strictly dominated by `FTTC-Receipt-PM` (`0.8481`) and `Shared` (`0.8484`) |
| `Static-UCB-K05+EWMA` | Stage 3B Tight (`n=30`) | `ridge_dense`: `mean_q = 0.9284`, `pareto_dq = -0.0115 pp`, `max_br = 1.0087` (vs `0.9995` `NoGuard`) | Worse tight `AutoBench` Pareto and higher `max_br` (`1.0087`) |
| `Static-UCB-K10+EWMA` | Stage 3B Tight (`n=30`) | `ridge_dense`: `mean_q = 0.9287`, `pareto_dq = -0.1295 pp`, `max_br = 0.9746` | Harms tight `AutoBench` Pareto quality (`-0.130 pp`) |

---

## 2. Out-of-Sample Non-Dev & Sealed Falsifications (`EV-1`–`EV-5`)

Every hypothesis promoted to Stage 4 and tested on untouched non-dev `{202, 303}` and blind sealed `EV-3`/`EV-4` that failed its pre-registered gate is preserved here:

1. **`FTTC-Receipt-PM` & `FTTC-Receipt-Shared` vs `EWMA-PM` (Family `F1` & `F2` Falsified):**
   - `FTTC-Receipt-PM` vs `EWMA-PM`: **`-0.1084 pp`** on sealed `EV-3` (`n=58`, `29/58` wins, `p = 0.8035`, `p_holm_global = 1.0`), **`-0.1222 pp`** on `EV-2` (`n=44`, `18/44` wins, `p = 0.2576`), and **`-0.2073 pp`** (`0/6` wins) on `EV-5` `mean_cost` Pareto curves—caused by its weaker `Factorized-Token-Ridge` offline base (`EV1A`: `LogMAE 0.6060` vs `Ridge-Dense 0.4927`, `-0.2078 pp`).
   - `FTTC-Receipt-Shared` vs `EWMA-PM`: **`-0.5722 pp`** on sealed `EV-3` (`n=58`, `22/58` wins, `p = 0.0332`, `p_holm_global = 0.5980`), collapsing on `EV3C_FusionBench_ThinkTest` (`0.3883` vs `EWMA-PM` `0.4121`, `-2.38 pp`) due to 19-dim shared contextual under-fitting over `T=600` short-prompt streams.
2. **Offline Predictor Capacity Null (`EV1A`, Family `F4` Falsified):**
   - Lower offline `Log-MAE` did **not** improve fixed-`Q_hat` routing: `Spline-Ridge` (`-18.73%` `LogMAE`) yielded `-0.0268 pp` (`7/24` wins, `p = 0.4274`); `HistGBR-Gamma` (`-22.07%` `LogMAE`) yielded `-0.2569 pp` (`11/24` wins, `p = 0.9664`); `HistGBR-LogSq` (`-23.82%` `LogMAE`) yielded `-0.2723 pp`; `GammaGLM-Dense` (`-10.03%` `LogMAE`) yielded `+0.0585 pp` (`p = 0.3902`).
3. **`Adaptive-EWMA-PM` Non-Significant vs `EWMA-PM` (Family `F3` Falsified):**
   - Across `n=72` clusters (`EV1B + EV3`), `Adaptive-EWMA-PM` scored `+0.0909 pp` (`39/72` wins, Wilcoxon `p = 0.1645`, `p_holm_family = 0.1645`, `p_holm_global = 1.0`), failing to achieve significance over `EWMA-PM` while `SignRun-EWMA` achieved `p_holm_family = 0.0349` (`45/72` wins).
4. **`ACI-Q90` Falsified vs Static `TrainP99` (`EV-4`, Family `F5` Falsified):**
   - `EWMA-PM+ACI-Q90` lost decisively to `EWMA-PM+TrainP99` on `max_br` (`0.9960` vs `0.9840`, only `2/36` wins, `p = 0.0000534`, `p_holm_global = 0.00123`). Initializing at `q_0 = 0` with `0.008` per-step decay left `ACI-Q90` identical to `NoGuard` on `AutoBench Sealed25` (`max_br = 1.2132`) and `EV4B Frontier` (`max_br = 1.1080`), whereas `TrainP99` cut `EV4B` `max_br` to `1.0389` (`0.00% > 1.05`). Even `TrainP99` could not eliminate `EV4A NonDev35` tail breaches (`max_br = 1.2883`, confirming Proposition 5).
5. **Frontier CoT Anomaly (`TrueC-PD` & Calibrators vs `PD-Base` on `Frontier HLE`):**
   - On `EV-5` `Frontier_202_HLE_LODO` and `Frontier_202_Combined_HLE+asym`, `PD-Base` outperformed both `EWMA-PM` and oracle `TrueC-PD` (`TrueC-PD` vs `PD-Base`: `-0.7527 pp` `ridge_dense`, `-0.5711 pp` `hgb` on `HLE_LODO`; `-0.7531 pp` / `-0.6688 pp` on `Combined`). Within-model CoT token cost on `HLE` is uncorrelated or negatively correlated with accuracy (`glm-4.6` `r = -0.1015, p = 0.0249`; `claude-sonnet-4` `r = -0.0480`), so penalizing realized long-CoT bills rejects high-accuracy frontier models (`gpt-5` / `gemini-2.5-pro`).
6. **`SignRun-EWMA` Regime Boundaries Preserved Honestly:**
   - Fails 24-test global Holm vs `EWMA-PM` (`p_holm_global = 0.3316`), is NS on `EV-2` alone (`+0.0309 pp, p = 0.6463`), and trails `BiCaR-Shared` by `2.22 pp` on linear-backbone `RB_202_MBPP_mixed` Pareto (`+0.0188 pp` vs `+2.2392 pp` over `EWMA-PM`).

---

## 3. Historical Preserved Negatives (Inherited & Re-Confirmed in `omega_inf_v2`)

1. **`BiCaR-Hier-Clip`:** Confirmed inferior to `EWMA-PM` on price shocks and inferior to `BiCaR-Shared` on `EV1B` (`+0.09 pp` vs `+0.15 pp` `Shared` on linear LODO) due to `75/173` shared-intercept leakage, `3.40x` slower forgetting, and wall-clock vs event-time decay mismatch; trails `SignRun-EWMA` on `EV-5` `SPROUT` and `Frontier` `hgb`.
2. **`Agg-FS-PerModel`:** Confirmed redundant/slower (`0.2376 ms/q`, `2.60x` slower than `SignRun-EWMA`; `251.94 KB`), loses to `SignRun-EWMA` on sealed `EV-3` (`0.6319` vs `0.6331` overall; `EV3C` `0.4064` vs `0.4144`), and remains statistically inferior to `BiCaR-Shared` on non-dev linear LODO.
3. **`StaleArmExplorer` (`EWMA-BA-Explore`, `Agg-FS-PM+Explore`):** Permanently retired per `previous_method_registry.json` after Path B falsification (`-0.130 pp, p=0.0273` on `PB-1` Ridge Mixed, `4/4` `PB-5` Pareto losses from `1.1%–2.6%` non-cut probe tax).
