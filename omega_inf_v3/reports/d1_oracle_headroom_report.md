# D1 Oracle Headroom & Bottleneck Decomposition Report (`omega_inf_v3`)

> **Dev Quarantine Compliance:** All experiments in this report use **dev-only splits (`split_seed=101`)**: `SPROUT-o3mini` (`RAGBench` LODO `te`/`ood`), `RouterBench-0shot` (`MBPP` LODO `te`/`ood`), `AutoBench-2026` (`Dev25` 50/25/25 fold — `Sealed25` untouched), `LLMRouterBench-Frontier` (`Dev25` 50/25/25 fold — final 25% untouched), and `FusionBench` (`data/raw/fusionbench_compact.parquet`, `math` LODO — `partial_test`/`think_test` untouched).  
> **Artifacts:** Script [exp_d1_oracle_headroom.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/experiments/exp_d1_oracle_headroom.py), raw runs [d1_oracle_headroom.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/d1_oracle_headroom.csv) (`7,520` rows), Pareto table [d1_pareto_decomposition.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/tables/d1_pareto_decomposition.csv) (`36` curves), margin diagnostics [d1_margin_diagnostics.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/tables/d1_margin_diagnostics.csv) (`752` rows), predictor diagnostics [d1_predictor_diagnostics.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/tables/d1_predictor_diagnostics.json).

---

## 1. Executive Summary

Across **5 dev benchmarks × 18 scenarios × 2 backbones (`ridge_dense`, `hgb`) × 5–7 budget fractions (`bf ∈ {0.03..0.50}`) × 2 seeds** (`376` streams, `100%` request coverage), decomposing routing headroom at **matched realized spend (`mean_cost` $/query)** establishes a clear bottleneck hierarchy:

1. **Outcome Oracle vs. Predictable Conditional Quality (`E[Y|x,m]`):**
   - Clairvoyant per-query outcome oracle (`PredC + TrueQ_Outcome [ORACLE: TrueQ_Outcome]`) gains **`+17.45 pp`** matched-spend Pareto quality over `PD-Base` (`+17.41 pp` HGB, `+17.50 pp` Ridge).
   - Separating *predictable conditional quality error* (`E[Y|x,m] - Q_hat`) from *irreducible per-query outcome noise* (`Y - E[Y|x,m]`) via our 3-fold out-of-fold multi-feature `E_Q_Proxy` (sparse TF-IDF + SVD + surface cues + domain/subdataset interactions + HistGBR/Ridge/DomainPrior blend) shows that **`+15.40 pp` (`88.3%`) of the `+17.45 pp` gap is irreducible outcome noise**, while **predictable conditional quality headroom (`PredC + E_Q_Proxy - PD-Base`) is `+2.05 pp` overall** — rising to **`+8.08 pp` on `FusionBench LODO/Combined`** and **`+4.03 pp` on `RouterBench LODO/Combined`**.
2. **Predictable Quality Error Dominates Cost Oracle Error (`2.7×` overall; up to `19×` under LODO):**
   - Cost oracle (`TrueC-PD [ORACLE: TrueCost]`) gains **`+0.76 pp`** matched-spend Pareto quality over `PD-Base` (`+0.54 pp` HGB, `+0.98 pp` Ridge), concentrated on tight budgets (`+1.19 pp` for `bf ≤ 0.10` vs `+0.62 pp` for `bf ≥ 0.20`) and price shocks (`+3.19 pp` `RouterBench Combined`, `+1.76 pp` `SPROUT Price_5x`).
   - Deployable cost calibrators already recover up to **`58%`** of the cost oracle (`Agg-FS-PerModel` `+0.44 pp`, `EWMA-PM` `+0.28 pp`, `SignRun-EWMA` `+0.28 pp`, `BiCaR-Shared` `+0.19 pp`).
3. **Controller Suboptimality (`OfflineLP` & `StaticLam*` vs. `PD-Base` / `Pathwise`):**
   - Holding `(Q_true, C_true)` fixed, `OfflineLP(Q_true, C_true) - TrueCQ-PD` is **`+1.28 pp`** Pareto (`+1.44 pp` pointwise at exact matched spend; **`+2.31 pp`** on tight `bf ≤ 0.10` vs `+0.79 pp` on `bf ≥ 0.20`).
   - Holding `(Q_hat, C_true)` fixed, `OfflineLP(Q_hat, C_true) - TrueC-PD` is **`+0.83 pp`** Pareto (`+0.78 pp` pointwise matched spend).
   - With unchanged `(Q_hat, C_hat)`, `[ORACLE: StaticLam*]` beats `PD-Base` by **`+0.82 pp`** Pareto (`0.00%` fallback vs `0.46%` for `PD-Base`), whereas deployable `Pathwise_PD` achieves **`-0.03 pp`** Pareto (`+2.31%` higher spend ratio without Pareto gain).
4. **`TrueC-PD` Is NOT an Upper Ceiling:**
   - `TrueC-PD` loses to `PD-Base` on `AutoBench_Dev25` (`-0.17 pp` ID, `-0.09 pp` Price_5x) and `RouterBench ID HGB` (`-0.09 pp`), and loses to `Agg-FS-PerModel` on `Frontier_Dev25 Price_5x HGB` (`-0.13 pp`), `FusionBench ID HGB` (`-0.14 pp`), `FusionBench LODO HGB` (`-0.06 pp`), and `RouterBench ID HGB` (`-0.19 pp`).
   - Three mechanisms explain this: (i) online dual-pacer oscillation & spend deflation (`OfflineLP(Q_hat, C_true)` beats `TrueC-PD` by `+0.83 pp`), (ii) injecting per-query `C_true` variance into close calls (`score_gap < 0.05` in `68.2%` of steps, raising arm-disagreement vs `TrueCQ-PD` from `83.40%` for `PD-Base` to `84.74%` for `TrueC-PD`), and (iii) Lipsey–Lancaster non-monotonicity when `Q_hat` remains misspecified (`Corr(C_true, Q_true)` within-model is `-0.290` on `Frontier_Dev25`).

---

## 2. Configuration Inventory & `E_Q_Proxy` Verification

| Config Group | Method Label | Selection Inputs | Controller / Calibrator | Oracle Tag |
| :--- | :--- | :--- | :--- | :--- |
| 1. `PredC + PredQ` | `PD-Base`, `EWMA-PM`, `SignRun-EWMA`, `BiCaR-Shared`, `Agg-FS-PerModel` | `(Q_hat, C_hat)` | `pd_base` (`η=0.02`) + online cost calibrator | Deployable |
| 2. `TrueC + PredQ` | `TrueC-PD` | `(Q_hat, C_true)` | `pd_base` (`η=0.02`) | `[ORACLE: TrueCost]` |
| 3A. `PredC + E_Q_Proxy` | `PredC+EQ_Proxy`, `TrueC+EQ_Proxy` | `(E_Q_Proxy, C_hat)` / `(E_Q_Proxy, C_true)` | `pd_base` (`η=0.02`) | `[ORACLE: EQ_Proxy]` |
| 3B. `PredC + TrueQ_Outcome` | `PredC+TrueQ_Outcome` | `(Q_true, C_hat)` | `pd_base` (`η=0.02`) | `[ORACLE: TrueQ_Outcome]` |
| 4. `TrueC + TrueQ_Outcome` | `TrueCQ-PD` | `(Q_true, C_true)` | `pd_base` (`η=0.02`) | `[ORACLE: TrueC+TrueQ]` |
| 5. `OfflineLPOracle` | `OfflineLP_TrueCQ_*`, `OfflineLP_HatQTrueC_*`, `OfflineLP_EQTrueC_*` | `(Q_sel, C_true)` | Fractional 1D dual LP at `target_b` & matched spend | `[ORACLE: OfflineLP]` |
| 6. Controller Variants | `Oracle_StaticLam` / `Pathwise_PD`, `Pathwise_EWMA` | `(Q_hat, C_hat)` | Stream-calibrated `λ*` / `pacer="pathwise"` | `[ORACLE: StaticLam*]` / Deployable |

### `E_Q_Proxy` Validation (Out-of-Fold Conditional Quality vs. `Q_hat`, from `d1_predictor_diagnostics.json`)

| Dataset | Ridge `Q_hat` MSE (ID / OOD) | `E_Q_Proxy` MSE (ID / OOD) | MSE Reduction (ID / OOD) | HGB `Q_hat` MSE (ID / OOD) | Within-Model `Corr(C_true, Q_true)` | Within-Model `Corr(ΔC, ΔQ)` (Ridge / HGB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SPROUT` (`RAGBench` OOD) | `0.1349 / 0.1540` | `0.1292 / 0.0692` | **`4.3% / 55.0%`** | `0.1301 / 0.1227` | `-0.168` | `-0.173 / -0.164` |
| `RouterBench` (`MBPP` OOD) | `0.1536 / 0.2477` | `0.1532 / 0.2302` | **`0.3% / 7.1%`** | `0.1530 / 0.2521` | `+0.008` | `-0.018 / -0.020` |
| `AutoBench_Dev25` | `0.0061 / —` | `0.0060 / —` | **`3.0% / —`** | `0.0067 / —` | `-0.162` | `-0.135 / -0.138` |
| `Frontier_Dev25` | `0.1514 / —` | `0.1431 / —` | **`5.5% / —`** | `0.1486 / —` | **`-0.290`** | `-0.152 / -0.183` |
| `FusionBench` (`math` OOD) | `0.1744 / 0.2243` | `0.1671 / 0.1608` | **`4.1% / 28.3%`** | `0.1729 / 0.2487` | `-0.132` | `-0.097 / -0.092` |

`E_Q_Proxy` reduces MSE on every ID and OOD split (up to `55.0%` on SPROUT OOD and `28.3%`–`35.3%` on FusionBench OOD), confirming it captures real predictable conditional quality signal (especially domain shift) without memorizing per-query outcome noise.

---

## 3. Master Matched-Spend Pareto Headroom Decomposition

All deltas below are **integrated matched-spend Pareto deltas (`mean_cost` $/query interpolation across the budget grid, in percentage points `pp`)** relative to `PD-Base` unless noted otherwise.

### 3.1 Grand Summary by Backbone & Dataset (`36` Pareto Curves)

| Slice | Cost_H (`TrueC-PD`) | EQ_Proxy_H (`PredC+EQ`) | TrueC+EQ_Proxy | Qual_Outcome_H (`PredC+TrueQ`) | Noise Gap (`TrueQ - EQ`) | Joint_H (`TrueCQ-PD`) | Inter_Outcome (`Joint - Cost - TrueQ`) | LP_Ctrl (`LP_TCQ - TCQ`) | LP_Ctrl_HatQ (`LP_HQ - TrueC`) | `Oracle_StaticLam` | `Pathwise_PD` | `EWMA-PM` | `Agg-FS-PM` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Grand Mean (All 36)** | **`+0.76`** | **`+2.05`** | **`+2.73`** | **`+17.45`** | **`+15.40`** | **`+17.60`** | **`-0.61`** | **`+1.28`** | **`+0.83`** | **`+0.82`** | **`-0.03`** | **`+0.28`** | **`+0.44`** |
| `backbone = hgb` | `+0.54` | `+2.10` | `+2.60` | `+17.41` | `+15.31` | `+17.53` | `-0.42` | `+1.28` | `+0.81` | `+0.85` | `-0.08` | `+0.32` | `+0.42` |
| `backbone = ridge_dense` | `+0.98` | `+2.00` | `+2.86` | `+17.50` | `+15.50` | `+17.67` | `-0.81` | `+1.28` | `+0.86` | `+0.78` | `+0.03` | `+0.25` | `+0.47` |
| `AutoBench_Dev25` | **`-0.13`** | `+1.27` | `+1.01` | `+4.41` | `+3.14` | `+4.38` | `+0.11` | `+0.54` | `+0.15` | `+0.14` | `+0.03` | `-0.01` | `+0.03` |
| `Frontier_Dev25` | `+0.48` | `+1.05` | `+1.60` | `+16.79` | `+15.74` | `+17.02` | `-0.25` | `+1.55` | `+1.50` | `+0.43` | `+0.00` | `+0.21` | `+0.24` |
| `FusionBench` | `+0.43` | **`+3.65`** | `+3.93` | `+23.59` | `+19.93` | `+23.93` | `-0.08` | `+1.85` | `+0.44` | `+0.53` | `+0.05` | `+0.10` | `+0.28` |
| `RouterBench` | `+1.68` | `+2.70` | `+3.98` | `+24.64` | `+21.94` | `+24.68` | **`-1.64`** | `+0.86` | `+0.86` | `+0.92` | `+0.06` | `+0.67` | `+1.31` |
| `SPROUT` | `+1.07` | `+0.96` | `+2.14` | `+12.62` | `+11.65` | `+12.65` | `-1.04` | `+1.11` | `+1.09` | `+1.54` | `-0.20` | `+0.40` | `+0.36` |

### 3.2 Full Dataset × Scenario Breakdown (Averaged Across Backbones, in `pp`)

| Dataset | Scenario | Cost_H | EQ_Proxy_H | TrueC+EQ | TrueQ_Out_H | Joint_H | Inter_Out | Inter_EQ | LP_TCQ−TCQ | LP_HQ−TC | StaticLam* | Pathwise | EWMA-PM | SignRun | BiCaR-Sh | Agg-FS-PM | TrueC−AggFS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AutoBench_Dev25` | `ID` | `-0.17` | `+1.26` | `+0.84` | `+4.40` | `+4.37` | `+0.14` | `-0.24` | `+0.54` | `+0.12` | `+0.14` | `+0.01` | `-0.01` | `-0.01` | `+0.05` | `+0.01` | **`-0.18`** |
| `AutoBench_Dev25` | `Price_5x` | `-0.09` | `+1.29` | `+1.18` | `+4.42` | `+4.40` | `+0.08` | `-0.01` | `+0.54` | `+0.18` | `+0.14` | `+0.06` | `-0.01` | `-0.01` | `+0.06` | `+0.05` | **`-0.15`** |
| `Frontier_Dev25` | `Cut025` | `+0.72` | `+1.11` | `+1.89` | `+17.10` | `+17.37` | `-0.45` | `+0.05` | `+1.33` | `+1.59` | `+0.35` | `+0.18` | `+0.30` | `+0.24` | `-0.02` | `+0.26` | `+0.46` |
| `Frontier_Dev25` | `ID` | `+0.39` | `+1.09` | `+1.60` | `+16.71` | `+16.88` | `-0.22` | `+0.12` | `+1.66` | `+1.49` | `+0.50` | `-0.04` | `+0.15` | `-0.04` | `-0.01` | `+0.20` | `+0.19` |
| `Frontier_Dev25` | `Price_5x` | `+0.32` | `+0.95` | `+1.31` | `+16.57` | `+16.83` | `-0.07` | `+0.03` | `+1.65` | `+1.43` | `+0.44` | `-0.13` | `+0.18` | `+0.16` | `-0.14` | `+0.27` | `+0.06` |
| `FusionBench` | `Combined` | `+0.43` | **`+8.03`** | `+7.95` | `+30.76` | `+31.63` | `+0.43` | `-0.51` | `+2.42` | `+0.39` | `+0.62` | `-0.01` | `-0.06` | `-0.12` | `+0.20` | `+0.33` | `+0.09` |
| `FusionBench` | `Cut025` | `+0.46` | `+0.97` | `+1.35` | `+19.32` | `+19.48` | `-0.30` | `-0.08` | `+0.82` | `+0.50` | `+0.35` | `+0.03` | `+0.15` | `+0.15` | `+0.06` | `+0.27` | `+0.20` |
| `FusionBench` | `ID` | `+0.41` | `+0.61` | `+1.08` | `+18.49` | `+18.45` | `-0.45` | `+0.06` | `+1.79` | `+0.50` | `+0.52` | `+0.11` | `+0.14` | `+0.19` | `+0.16` | `+0.33` | `+0.08` |
| `FusionBench` | `LODO` | `+0.42` | **`+8.14`** | `+8.19` | `+30.99` | `+31.56` | `+0.15` | `-0.37` | `+2.55` | `+0.41` | `+0.70` | `+0.04` | `+0.14` | `+0.05` | `+0.23` | `+0.40` | `+0.02` |
| `FusionBench` | `Price_5x` | `+0.43` | `+0.52` | `+1.09` | `+18.36` | `+18.54` | `-0.24` | `+0.14` | `+1.66` | `+0.41` | `+0.47` | `+0.10` | `+0.11` | `+0.17` | `-0.07` | `+0.10` | `+0.33` |
| `RouterBench` | `Combined` | **`+3.19`** | `+4.11` | `+6.34` | `+27.73` | `+27.86` | **`-3.06`** | `-0.96` | `+1.13` | `+0.92` | `+0.93` | `+0.21` | `+1.78` | `+1.86` | `+1.06` | `+2.58` | `+0.60` |
| `RouterBench` | `ID` | `+0.12` | `+0.05` | `+0.35` | `+20.53` | `+20.54` | `-0.11` | `+0.18` | `+0.28` | `+0.51` | `+0.66` | `+0.05` | `+0.05` | `+0.05` | `+0.06` | `+0.11` | `+0.01` |
| `RouterBench` | `LODO` | `+1.72` | `+3.94` | `+5.26` | `+25.67` | `+25.63` | `-1.75` | `-0.40` | `+1.16` | `+1.14` | `+1.17` | `-0.07` | `+0.19` | `+0.28` | `+1.15` | `+1.23` | `+0.49` |
| `SPROUT` | `Combined` | `+1.16` | `+1.34` | `+1.94` | `+12.33` | `+12.71` | `-0.78` | `-0.56` | `+1.40` | `+1.23` | `+1.86` | `-0.50` | `+0.36` | `+0.51` | `+0.17` | `+0.48` | `+0.69` |
| `SPROUT` | `Cut025` | `+0.91` | `+0.45` | `+1.92` | `+12.26` | `+12.33` | `-0.83` | `+0.57` | `+0.97` | `+1.21` | `+1.63` | `-0.28` | `-0.11` | `+0.01` | `-0.05` | `-0.12` | `+1.04` |
| `SPROUT` | `ID` | `+0.50` | `+0.66` | `+1.40` | `+12.36` | `+12.30` | `-0.56` | `+0.24` | `+1.07` | `+1.18` | `+1.57` | `-0.19` | `-0.13` | `-0.11` | `+0.05` | `-0.04` | `+0.55` |
| `SPROUT` | `LODO` | `+1.03` | `+1.91` | `+2.30` | `+11.95` | `+11.85` | `-1.13` | `-0.64` | `+0.99` | `+0.68` | `+1.45` | `+0.01` | `+0.70` | `+0.66` | `+0.44` | `+0.46` | `+0.56` |
| `SPROUT` | `Price_5x` | `+1.76` | `+0.45` | `+3.15` | `+14.18` | `+14.05` | `-1.89` | **`+0.94`** | `+1.12` | `+1.12` | `+1.16` | `-0.04` | `+1.20` | `+1.06` | `+0.09` | `+1.03` | `+0.71` |

### 3.3 Budget Regime Stratification (Tight `bf ≤ 0.10` vs. Medium `bf ≥ 0.20`, Pointwise & Matched-Spend LP)

| Comparison | All Budgets (`n=376`) | Tight (`bf ≤ 0.10`, `n=160`) | Medium (`bf ≥ 0.20`, `n=216`) | Δ Budget Ratio (All) |
| :--- | :---: | :---: | :---: | :---: |
| `TrueC-PD - PD-Base` (`Cost_H`) | `+0.86 pp` (`69.9%` wins) | **`+1.19 pp`** (`66.9%` wins) | `+0.62 pp` (`72.2%` wins) | `-0.50%` |
| `PredC+EQ_Proxy - PD-Base` (`EQ_Proxy_H`) | `+1.95 pp` (`87.8%` wins) | `+1.38 pp` (`83.8%` wins) | **`+2.37 pp`** (`90.7%` wins) | `+2.07%` |
| `PredC+TrueQ_Outcome - PD-Base` | `+16.24 pp` (`100%` wins) | `+15.78 pp` (`100%` wins) | `+16.59 pp` (`100%` wins) | `-7.52%` |
| `TrueCQ-PD - PD-Base` (`Joint_H`) | `+16.50 pp` (`100%` wins) | `+16.44 pp` (`100%` wins) | `+16.55 pp` (`100%` wins) | `-8.39%` |
| `OfflineLP(Q_true,C_true, c_TrueCQ) - TrueCQ-PD` | **`+1.44 pp`** (`95.7%` wins) | **`+2.31 pp`** (`100%` wins) | `+0.79 pp` (`92.6%` wins) | **`0.00%`** (exact match) |
| `OfflineLP(Q_hat,C_true, c_TrueC) - TrueC-PD` | **`+0.78 pp`** (`82.2%` wins) | `+0.77 pp` (`78.8%` wins) | `+0.78 pp` (`84.7%` wins) | `+0.07%` |
| `OfflineLP(E_Q,C_true, c_PD) - PD-Base` | `+3.77 pp` (`97.1%` wins) | — | — | `0.00%` (exact match) |
| `Oracle_StaticLam - PD-Base` | `+0.87 pp` (`82.4%` wins) | `+0.96 pp` (`76.2%` wins) | `+0.81 pp` (`87.0%` wins) | `+1.94%` |
| `Pathwise_PD - PD-Base` | `+0.04 pp` (`54.0%` wins) | `-0.00 pp` (`51.9%` wins) | `+0.06 pp` (`55.6%` wins) | `+2.31%` |

**`AutoBench_Dev25` Ultra-Tight Tail (`bf ∈ {0.03, 0.06, 0.10}`):**
- `bf = 0.03`: `PD-Base = 0.9225` (`BR = 0.9727`, `fallback = 1.56%`), `TrueC-PD = 0.9194` (`BR = 0.9406`), `Agg-FS-PerModel = 0.9236` (`BR = 0.9553`), `PredC+EQ_Proxy = 0.9285` (`BR = 1.0184`), `TrueCQ-PD = 0.9647` (`BR = 0.9550`), `OfflineLP_TrueCQ_MatchedTrueCQ = 0.9801` (`BR = 0.9550`), `OfflineLP_HatQTrueC_MatchedTrueC = 0.9284` (`BR = 0.9406`).
- `bf = 0.06`: `PD-Base = 0.9293`, `TrueC-PD = 0.9274`, `Agg-FS-PerModel = 0.9298`, `PredC+EQ_Proxy = 0.9390`, `TrueCQ-PD = 0.9720`, `OfflineLP_TrueCQ_MatchedTrueCQ = 0.9825`.
- `bf = 0.10`: `PD-Base = 0.9327`, `TrueC-PD = 0.9308`, `Agg-FS-PerModel = 0.9325`, `PredC+EQ_Proxy = 0.9462`, `TrueCQ-PD = 0.9760`, `OfflineLP_TrueCQ_MatchedTrueCQ = 0.9830`.

---

## 4. Non-Additivity of Cost & Quality Errors

Comparing `Joint_H` against `Cost_H + Qual_H` proves **sub-additivity under outcome oracle** (`-0.61 pp` mean interaction across all 36 curves):
- On `RouterBench Combined`, `Cost_H = +3.19 pp` and `TrueQ_Outcome_H = +27.73 pp`, yet `Joint_H = +27.86 pp` (**`-3.06 pp` interaction**): knowing `Q_true` already avoids `0`-score models regardless of price hikes, shrinking the marginal value of `C_true`. Similarly on `SPROUT Price_5x` (`-1.89 pp`) and `RouterBench LODO` (`-1.75 pp`).
- Under predictable conditional quality (`E_Q_Proxy`), the average interaction is near-zero (`-0.08 pp`) but **regime-dependent**: on `SPROUT Price_5x`, combining `TrueC + E_Q_Proxy` yields **`+0.94 pp` positive synergy** (`+3.15 pp` vs `1.76 + 0.45 = +2.21 pp`), whereas on `RouterBench Combined` it is `-0.96 pp` sub-additive.

---

## 5. Routing-Score Margin & Close-Call Error Concentration

From `d1_margin_diagnostics.csv` (`s_(1) - s_(2)` at non-fallback steps, comparing chosen arm against `TrueCQ-PD`):

| Dataset | Policy | `score_gap` `p10 / p50 / p90` | `% Close` (`score<0.05`) | `% Close` (`ΔQ_hat<0.05`) | `% Close` (Both) | Err Rate All / Close / Far (`%`) | Share of Errors on Close (`%` Both / Score) | Share of Net `Q`-Loss on Close (`%` Both) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Datasets** | `PD-Base` | `0.005 / 0.033 / 0.117` | `67.1%` | `60.6%` | `52.6%` | `83.4 / 85.6 / 81.5` | `53.8% / 69.4%` | `48.7%` |
| **All Datasets** | `TrueC-PD` | `0.004 / 0.032 / 0.113` | `68.2%` | `61.7%` | `54.9%` | **`84.7 / 86.3 / 82.6`** | `55.9% / 70.3%` | `51.4%` |
| `AutoBench_Dev25` | `PD-Base` | `0.001 / 0.011 / 0.038` | **`92.6%`** | **`95.3%`** | **`91.7%`** | `89.9 / 89.6 / 89.4` | **`91.4% / 92.3%`** | **`87.3%`** |
| `Frontier_Dev25` | `PD-Base` | `0.005 / 0.038 / 0.158` | `59.8%` | `57.9%` | `49.8%` | `73.4 / 76.5 / 70.5` | `51.9% / 63.9%` | `44.3%` |
| `FusionBench` | `PD-Base` | `0.006 / 0.041 / 0.133` | `59.2%` | `55.1%` | `42.7%` | `76.3 / 82.8 / 71.8` | `46.1% / 65.3%` | `37.6%` |
| `RouterBench` | `PD-Base` | `0.007 / 0.044 / 0.168` | `55.1%` | `42.2%` | `36.3%` | `88.9 / 89.3 / 88.6` | `36.5% / 55.6%` | `37.2%` |
| `SPROUT` | `PD-Base` | `0.005 / 0.029 / 0.091` | `72.2%` | `59.3%` | `52.1%` | `89.5 / 89.2 / 90.1` | `51.9% / 72.4%` | `47.9%` |

Across budgets (non-AutoBench), as `bf` loosens from `0.05` to `0.50`, median score margin shrinks from `0.047` to `0.032` (`% close_score < 0.05` rises from `53.5%` to `67.7%`, `% close_both` rises from `32.6%` to `54.5%`), and the share of errors on close calls (`score < 0.05`) rises from `59.0%` to `68.6%`. Overall, **`69.4%` of all `PD-Base` routing disagreements with `TrueCQ-PD` occur on tight-margin queries (`score_gap < 0.05`)**, and on `AutoBench_Dev25` **`92.3%` of errors and `87.3%` of net quality loss** concentrate in close calls.

---

## 6. Why `TrueC-PD` Is NOT an Upper Ceiling

In **13 of 36** Pareto curves, `TrueC-PD` yields `< +0.25 pp` over `PD-Base` or outright loses to `PD-Base` / `Agg-FS-PerModel`:
- `AutoBench_Dev25 ID` (`HGB`: `-0.188 pp` vs `PD-Base`, `-0.131 pp` vs `Agg-FS-PerModel`; `Ridge`: `-0.161 pp` vs `PD-Base`, `-0.229 pp` vs `Agg-FS-PerModel`)
- `AutoBench_Dev25 Price_5x` (`HGB`: `-0.073 pp` vs `PD-Base`, `-0.101 pp` vs `Agg-FS-PerModel`; `Ridge`: `-0.116 pp` vs `PD-Base`, `-0.195 pp` vs `Agg-FS-PerModel`)
- `Frontier_Dev25 Price_5x HGB` (`+0.151 pp` vs `PD-Base`, losing **`-0.132 pp`** to `Agg-FS-PerModel` `+0.286 pp`; at `bf=0.10`, `TrueC-PD = 0.6520` vs `PD-Base = 0.6550` vs `EWMA-PM = 0.6600` vs `OfflineLP(Q_hat, C_true) = 0.6760`)
- `FusionBench ID HGB` (`-0.139 pp` vs `Agg-FS-PerModel`), `FusionBench LODO HGB` (`-0.063 pp` vs `Agg-FS-PerModel`), `RouterBench ID HGB` (`-0.088 pp` vs `PD-Base`, `-0.194 pp` vs `Agg-FS-PerModel`).

**Three empirically verified mechanisms explain why `TrueC-PD` is not an upper bound:**
1. **Dual-Pacer Oscillation & Opportunistic Underspend (`OfflineLP(Q_hat, C_true) - TrueC-PD = +0.83 pp`):** `TrueC-PD` uses the reactive online dual step `Δλ ∝ (c_t - b)/b`, while heavy-tailed realized `C_true(x, m)` induces `argmax_m [Q_hat - λ C_true]` to chase low-cost realizations (`budget_ratio` drops to `0.9384` vs `0.9434` for `PD-Base`, and `λ` spikes to `68.8` vs LP optimal `λ* = 8.0` on `Frontier Price_5x HGB bf=0.10`). Fixing only the controller via `OfflineLP(Q_hat, C_true)` adds `+1.50 pp` on `Frontier_Dev25` and `+1.09 pp` on `SPROUT`.
2. **Per-Query Cost-Noise Injection on Close Calls (`68.2%` with `score_gap < 0.05`):** When `Q_hat` is misspecified and within-model `(C_true, Q_true)` and `(ΔC, ΔQ)` are coupled (`Corr(C_true, Q_true) = -0.290` on `Frontier_Dev25`, `-0.168` on `SPROUT`, `-0.162` on `AutoBench`; `Corr(ΔC, ΔQ) = -0.183` on `Frontier HGB`), smooth model-level calibrators (`EWMA-PM`, `Agg-FS-PerModel`) track `5×` tariff shifts without reacting to noisy per-query output-token length fluctuations. `TrueC-PD` reacts to per-query `C_true` noise on close calls, raising overall arm-disagreement with `TrueCQ-PD` (`84.74%` vs `83.40%` for `PD-Base`).
3. **Theory of the Second Best (Partial-Oracle Non-Monotonicity):** Replacing `C_hat → C_true` while leaving `Q_hat` misspecified and `λ` unoptimized is not Pareto-monotone; both `OfflineLP(Q_hat, C_true)` and `PredC + E_Q_Proxy` (`+2.05 pp`) outperform `TrueC-PD` (`+0.76 pp`) substantially.

---

## 7. Concrete Design Implications for `omega_inf_v3`

1. **Primary Ceiling Is Quality Calibration Under Shift (`+2.05 pp` overall, `+8.14 pp` OOD) + Tight-Budget Control (`+1.28 pp` / `+2.31 pp` tight), NOT Ex-Ante Dollar Prediction (`+0.76 pp`):**
   - `omega_inf_v3` will capture far more Pareto gain by improving **OOD / contextual quality estimation & epistemic shrinkage** (especially on `FusionBench`, `RouterBench`, and `SPROUT` LODO) and **low-variance dual pacing on tight budgets** than by squeezing the remaining `~0.3 pp` gap between `Agg-FS-PerModel` (`+0.44 pp`) and `TrueC-PD` (`+0.76 pp`).
2. **Avoid Naive `pathwise` Pacing:** `Pathwise_PD` loses `-0.03 pp` Pareto while inflating `budget_ratio` by `+2.31%`; instead, design a **variance-damped / smoothed dual controller** (targeting `Oracle_StaticLam`'s `+0.82 pp` gain without future knowledge, especially reducing tight-budget `bf ≤ 0.10` lag where `OfflineLP` finds `+2.31 pp`).
3. **Never Treat `TrueC-PD` as a Hard Upper Bound in Evaluation Gates:** Report `TrueC-PD` explicitly as `[ORACLE: TrueCost]` alongside `OfflineLP(Q_hat, C_true)` and `OfflineLP(Q_true, C_true)` at matched realized spend.
