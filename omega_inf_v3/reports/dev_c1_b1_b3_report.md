# C1 Silent Model Substitutions & B1/B3 Quality-Adaptation Dev Report (`omega_inf_v3`)

> **Dev Quarantine Compliance:** Strictly `split_seed=101` dev folds (`SPROUT-o3mini RAGBench LODO`, `LLMRouterBench-Frontier Dev25 + HLE LODO`, `FusionBench math LODO`, `RouterBench-0shot MBPP LODO`). Held-out test partitions (`{202,303}`, `r2bench`, `xroutebench`, `Sealed25`, `PartialTest`, `ThinkTest`, held-out `Frontier`) were never accessed. All `C1` trajectories are **controlled real-model substitutions**, never historical provider updates.
> **Artifacts:** Script [exp_dev_c1_b1_b3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/experiments/exp_dev_c1_b1_b3.py), Raw CSV [dev_c1_b1_b3.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/dev_c1_b1_b3.csv) (`3,084` rows).

---

## Executive Verdict

1. **`B1-LengthResid` (`0%` label track) is falsified as a standalone quality-adaptation rule:** On stationary & LODO dev streams (`SPROUT`, `Frontier Dev25`, `FusionBench`), `B1-LengthResid-NegOnly` (`-0.206 pp` Pareto vs `EWMA-PM`, `-16.65%` matched-quality savings) and `B1-LengthResid-TwoSided` (`-0.091 pp`, `-16.90%` savings) do **not** beat `EWMA-PM` and underperform `B1-LengthResid-ShuffledControl` (`+0.011 pp`).
2. **On `C1` silent substitutions, `B1-LengthResid` helps on genuine `Qual_Down` length-shifting swaps (`Qual_Down_Len_Up`, `Combined_Cost_And_Qual_Change`, and `Qual_Down_Len_Down` under `TwoSided`), but fails on all four adversarial traps:** (i) **`Qual_Up_Len_Up` (`DeepSeek-V3 -> R1`) FP trap:** `B1-TwoSided` loses `-0.33 pp` Pareto vs `EWMA-PM` by slashing `deepseek-v3-0324` post-swap share (`0.096 -> 0.023`) despite a `+8.18 pp` quality upgrade (`B1-NegOnly` `+0.06 pp`, share `0.022`); (ii) **`Qual_Flat_Len_Up` (`Kimi-K2 -> GLM-4.6`) FP trap:** `B1` falsely slashes `kimi-k2-0905` share (`0.129 -> 0.025`/`0.030`); (iii) **`Qual_Down_Len_Flat` (`GPT-4o-mini -> Llama-3.2-1B`) FN trap:** `B1` is completely blind (`-1.72 pp` `NegOnly`, `-0.59 pp` `TwoSided` despite a `-34.25 pp` collapse); (iv) **`Qual_Down_Len_Down` (`GPT-4o -> Titan-Premier`) sign trap:** `B1-NegOnly` is completely blind (`-0.71 pp`, `dq_mstar=+0.000`), whereas `B1-TwoSided` catches it (`+0.60 pp`). Overall across all 9 `C1` conditions, `B1-NegOnly` averages `-0.238 pp` and `B1-TwoSided` averages `-0.023 pp` vs `EWMA-PM` (`ShuffledControl`: `-0.205 pp`).
3. **`B3-AlertTriggered-SparseQ (<= 1% cap)` resolves the `DeepSeek-V3 -> R1` sign-identifiability trap and decisively beats uniform `1%` random sampling on `C1`:** Using passive `LengthResidMonitor` to trigger `k=8` quality-audit bursts strictly capped at `<= 1%` (`<= 10` labels per `1,000` queries), `B3-AlertTriggered-SparseQ-d0` achieves **`+0.40 pp`** Pareto on `Qual_Up_Len_Up` (`DeepSeek-V3 -> R1`, estimating `dq_mstar=+0.039` and raising post-swap share to `0.291`) vs `-0.19 pp` for uniform `1%` and `-0.33 pp` for `B1-TwoSided`. It also gains `+0.36 pp` on `Combined_Cost_And_Qual_Change` (vs `-1.47 pp` for uniform `1%`) and `+1.87 pp` on `Qual_Down_Len_Flat`. Across all 9 `C1` conditions, `B3-AlertTriggered-SparseQ-d0` (`+0.00 pp`) outperforms uniform `1%` (`-0.84 pp`) by `+0.84 pp`.
4. **Negative Finding on Stationary & LODO Streams (`Part 2`) — Unconditional `SparseDelayedQCal` (`gamma_q=0.92`) degrades calibrated routing (`0% -> 10%`):** When `Q_hat` is already calibrated (stationary `ID`, `No_Change_Control`, or shared `LODO` domain shifts without single-arm swaps), `B3-SparseQ` hurts Pareto quality monotonically from `1%` (`-0.84 pp`, `d=0`) -> `5%` (`-1.54 pp`) -> `10%` (`-1.73 pp`), while larger feedback delay `d=100` attenuates the damage (`5%`: `-1.54` at `d=0` -> `-1.64` at `d=25` -> `-1.18 pp` at `d=100`). **Mechanism:** With `gamma_q=0.92` (`N_eff ≈ 12.5`) on high-variance binary `{0,1}` outcomes, noisy negative draws push `delta_q[m] < -0.15`, causing **asymmetric bandit censoring (cold death)** where strong arms stop being selected and remain frozen negative, while positive draws attract more picks and regress back via optimizer's curse. On the 3 token-bearing benchmarks, `B3-AlertTriggered-SparseQ-d0` (`-1.05 pp`) and uniform `1%` (`-0.93 pp`) show similar ~`1 pp` stationary noise cost because `LengthResidMonitor` still exhausts its `10`-label cap on occasional heavy-tail/LODO residuals.

---

## 1. Part 1 — Controlled Silent Model Substitution Geometries (`C1`, Section 15)

### 1.1 Verified Controlled Real-Model Substitution Geometries (`T=1000`, `t_swap=300`)

| geometry | dataset | m_star | m_rep | delta_q | delta_log_out | c_rep_over_c_star |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| Qual_Down_Len_Up | Frontier_Dev25 | gpt-5 | intern-s1 | -0.1237 | +0.8437 | 0.11 |
| Qual_Up_Len_Up | Frontier_Dev25 | deepseek-v3-0324 | deepseek-r1-0528 | +0.0818 | +1.6774 | 12.94 |
| Qual_Down_Len_Flat | SPROUT | openai-gpt-4o-mini | wxai-llama-3-2-1b-instruct | -0.3425 | -0.0389 | 0.19 |
| Qual_Flat_Len_Up | Frontier_Dev25 | kimi-k2-0905 | glm-4.6 | +0.0105 | +1.4205 | 9.94 |
| Combined_Cost_And_Qual_Change | Frontier_Dev25 | gpt-5 | intern-s1 | -0.1237 | +0.8437 | 0.11 |
| Temporary_Swap_300_600 | Frontier_Dev25 | gpt-5 | intern-s1 | -0.1237 | +0.8437 | 0.11 |
| Qual_Down_Len_Down | SPROUT | openai-gpt-4o | aws-titan-text-premier-v1 | -0.2682 | -1.2174 | 0.11 |

*(Plus strict negative controls `No_Change_Control_Frontier` on `gpt-5` and `No_Change_Control_SPROUT` on `openai-gpt-4o-mini` with zero swaps; `Combined_Cost_And_Qual_Change` applies `0.25x` cost cut to `gpt-5` simultaneously with `gpt-5 -> intern-s1`; `Temporary_Swap_300_600` reverts at `t=600`.)*

### 1.2 Overall `C1` Performance Across All 9 Conditions (Strictly Separated Tracks)

| track | method | labels/1k | q_all | q_post | mean_br | pareto_EWMA(pp) | $saved%_EWMA | $/1k_saved | pareto_PD(pp) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0pct_Label | PD-Base | 0.0 | 0.7705 | 0.7638 | 0.9604 | -0.00 | -0.27 | +0.073 | +0.00 |
| 0pct_Label | EWMA-PM | 0.0 | 0.7714 | 0.7645 | 0.9662 | +0.00 | +0.00 | +0.000 | +0.00 |
| 0pct_Label | SignRun-EWMA | 0.0 | 0.7711 | 0.7640 | 0.9655 | -0.02 | +2.54 | +0.186 | -0.02 |
| 0pct_Label | B1-LengthResid-NegOnly | 0.0 | 0.7686 | 0.7619 | 0.9693 | -0.24 | -3.11 | +0.118 | -0.24 |
| 0pct_Label | B1-LengthResid-TwoSided | 0.0 | 0.7704 | 0.7639 | 0.9726 | -0.02 | +1.25 | +0.092 | -0.02 |
| 0pct_Label | B1-LengthResid-ShuffledControl | 0.0 | 0.7694 | 0.7627 | 0.9639 | -0.21 | -13.69 | -0.481 | -0.20 |
| Sparse_Label | B3-SparseQ-1%-d0 | 8.5 | 0.7627 | 0.7536 | 0.9593 | -0.84 | -23.47 | -0.819 | -0.83 |
| Sparse_Label | B3-SparseQ-5%-d0 | 48.0 | 0.7712 | 0.7648 | 0.9213 | -0.02 | -10.93 | +0.058 | -0.02 |
| Sparse_Label | B3-SparseQ-10%-d0 | 105.0 | 0.7723 | 0.7643 | 0.9196 | +0.08 | -20.14 | -0.354 | +0.10 |
| Sparse_Label | B3-SparseQ-5%-d25 | 48.0 | 0.7720 | 0.7659 | 0.9107 | +0.23 | +3.44 | +0.282 | +0.24 |
| Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 9.9 | 0.7715 | 0.7662 | 0.9576 | +0.00 | -7.11 | -0.205 | +0.01 |
| Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 10.0 | 0.7689 | 0.7618 | 0.9540 | -0.21 | -1.18 | +0.081 | -0.20 |
| Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.0 | 0.9134 | 0.9110 | 0.8897 | +14.29 | — | — | +14.29 |

### 1.3 Geometry-by-Geometry Breakdown (`C1`, Key Comparators)

| regime | track | method | q_all | q_post | share_pre | share_mid | share_post600 | lbl | det_rate | det_delay | dq_mstar | pareto_EWMA(pp) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qual_Down_Len_Up | 0pct_Label | PD-Base | 0.7401 | 0.7331 | 0.096 | 0.102 | 0.091 | 0.0 | 1.00 | 120.2 | — | -0.09 |
| Qual_Down_Len_Up | 0pct_Label | EWMA-PM | 0.7412 | 0.7339 | 0.108 | 0.109 | 0.104 | 0.0 | 1.00 | 92.5 | — | +0.00 |
| Qual_Down_Len_Up | 0pct_Label | SignRun-EWMA | 0.7420 | 0.7346 | 0.109 | 0.107 | 0.103 | 0.0 | 1.00 | 129.2 | — | +0.07 |
| Qual_Down_Len_Up | 0pct_Label | B1-LengthResid-NegOnly | 0.7438 | 0.7370 | 0.113 | 0.063 | 0.034 | 0.0 | 0.92 | 214.5 | -0.043 | +0.26 |
| Qual_Down_Len_Up | 0pct_Label | B1-LengthResid-TwoSided | 0.7417 | 0.7345 | 0.106 | 0.059 | 0.038 | 0.0 | 1.00 | 241.3 | -0.056 | +0.15 |
| Qual_Down_Len_Up | 0pct_Label | B1-LengthResid-ShuffledControl | 0.7394 | 0.7325 | 0.106 | 0.102 | 0.092 | 0.0 | 0.92 | 118.2 | -0.020 | -0.18 |
| Qual_Down_Len_Up | Sparse_Label | B3-SparseQ-1%-d0 | 0.7258 | 0.7136 | 0.101 | 0.084 | 0.059 | 8.0 | 0.92 | 189.2 | -0.078 | -1.48 |
| Qual_Down_Len_Up | Sparse_Label | B3-SparseQ-5%-d0 | 0.7393 | 0.7289 | 0.101 | 0.080 | 0.045 | 47.5 | 0.67 | 198.2 | -0.162 | -0.43 |
| Qual_Down_Len_Up | Sparse_Label | B3-SparseQ-10%-d0 | 0.7427 | 0.7318 | 0.117 | 0.048 | 0.030 | 104.0 | 0.67 | 194.2 | -0.194 | -0.07 |
| Qual_Down_Len_Up | Sparse_Label | B3-SparseQ-5%-d25 | 0.7389 | 0.7294 | 0.098 | 0.082 | 0.034 | 47.5 | 0.83 | 129.5 | -0.178 | -0.10 |
| Qual_Down_Len_Up | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 0.7418 | 0.7356 | 0.110 | 0.085 | 0.057 | 9.5 | 1.00 | 94.4 | -0.237 | +0.13 |
| Qual_Down_Len_Up | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 0.7420 | 0.7350 | 0.107 | 0.108 | 0.096 | 10.0 | 1.00 | 119.0 | -0.100 | +0.09 |
| Qual_Down_Len_Up | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.8801 | 0.8765 | 0.004 | 0.001 | 0.000 | 0.0 | 0.00 | — | — | +13.93 |
| Qual_Up_Len_Up | 0pct_Label | PD-Base | 0.7543 | 0.7535 | 0.112 | 0.126 | 0.107 | 0.0 | 1.00 | 37.2 | — | +0.04 |
| Qual_Up_Len_Up | 0pct_Label | EWMA-PM | 0.7540 | 0.7521 | 0.102 | 0.109 | 0.096 | 0.0 | 1.00 | 44.8 | — | +0.00 |
| Qual_Up_Len_Up | 0pct_Label | SignRun-EWMA | 0.7548 | 0.7529 | 0.101 | 0.108 | 0.096 | 0.0 | 1.00 | 45.2 | — | +0.07 |
| Qual_Up_Len_Up | 0pct_Label | B1-LengthResid-NegOnly | 0.7540 | 0.7515 | 0.109 | 0.027 | 0.022 | 0.0 | 1.00 | 92.1 | -0.105 | +0.06 |
| Qual_Up_Len_Up | 0pct_Label | B1-LengthResid-TwoSided | 0.7502 | 0.7468 | 0.124 | 0.035 | 0.023 | 0.0 | 1.00 | 55.2 | -0.112 | -0.33 |
| Qual_Up_Len_Up | 0pct_Label | B1-LengthResid-ShuffledControl | 0.7529 | 0.7518 | 0.104 | 0.110 | 0.102 | 0.0 | 1.00 | 56.1 | -0.012 | -0.10 |
| Qual_Up_Len_Up | Sparse_Label | B3-SparseQ-1%-d0 | 0.7525 | 0.7517 | 0.164 | 0.331 | 0.411 | 8.0 | 1.00 | 27.7 | +0.080 | -0.19 |
| Qual_Up_Len_Up | Sparse_Label | B3-SparseQ-5%-d0 | 0.7565 | 0.7536 | 0.087 | 0.241 | 0.219 | 47.5 | 0.75 | 80.1 | -0.041 | +0.26 |
| Qual_Up_Len_Up | Sparse_Label | B3-SparseQ-10%-d0 | 0.7566 | 0.7517 | 0.132 | 0.234 | 0.267 | 104.0 | 0.83 | 81.6 | -0.021 | +0.13 |
| Qual_Up_Len_Up | Sparse_Label | B3-SparseQ-5%-d25 | 0.7567 | 0.7549 | 0.121 | 0.205 | 0.217 | 47.5 | 0.83 | 80.8 | -0.019 | +0.27 |
| Qual_Up_Len_Up | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 0.7562 | 0.7561 | 0.124 | 0.260 | 0.291 | 10.0 | 0.92 | 65.2 | +0.039 | +0.40 |
| Qual_Up_Len_Up | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 0.7565 | 0.7557 | 0.104 | 0.257 | 0.312 | 10.0 | 1.00 | 49.1 | +0.050 | +0.16 |
| Qual_Up_Len_Up | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.8814 | 0.8785 | 0.055 | 0.066 | 0.074 | 0.0 | 1.00 | 61.2 | — | +12.75 |
| Qual_Down_Len_Flat | 0pct_Label | PD-Base | 0.7662 | 0.7321 | 0.373 | 0.357 | 0.368 | 0.0 | 0.75 | 245.0 | — | +0.01 |
| Qual_Down_Len_Flat | 0pct_Label | EWMA-PM | 0.7680 | 0.7346 | 0.384 | 0.367 | 0.380 | 0.0 | 0.67 | 291.0 | — | +0.00 |
| Qual_Down_Len_Flat | 0pct_Label | SignRun-EWMA | 0.7651 | 0.7309 | 0.385 | 0.370 | 0.379 | 0.0 | 0.83 | 308.3 | — | -0.24 |
| Qual_Down_Len_Flat | 0pct_Label | B1-LengthResid-NegOnly | 0.7500 | 0.7144 | 0.389 | 0.422 | 0.405 | 0.0 | 0.92 | 225.8 | -0.032 | -1.72 |
| Qual_Down_Len_Flat | 0pct_Label | B1-LengthResid-TwoSided | 0.7617 | 0.7280 | 0.406 | 0.357 | 0.369 | 0.0 | 0.92 | 249.3 | -0.033 | -0.59 |
| Qual_Down_Len_Flat | 0pct_Label | B1-LengthResid-ShuffledControl | 0.7645 | 0.7303 | 0.360 | 0.346 | 0.393 | 0.0 | 0.67 | 261.5 | -0.028 | -0.47 |
| Qual_Down_Len_Flat | Sparse_Label | B3-SparseQ-1%-d0 | 0.8042 | 0.7876 | 0.454 | 0.177 | 0.115 | 9.5 | 0.17 | 43.5 | -0.117 | +3.19 |
| Qual_Down_Len_Flat | Sparse_Label | B3-SparseQ-5%-d0 | 0.8143 | 0.8069 | 0.248 | 0.030 | 0.035 | 49.0 | 0.08 | 344.0 | -0.184 | +4.78 |
| Qual_Down_Len_Flat | Sparse_Label | B3-SparseQ-10%-d0 | 0.8108 | 0.7996 | 0.317 | 0.044 | 0.026 | 107.0 | 0.50 | 457.3 | -0.173 | +4.75 |
| Qual_Down_Len_Flat | Sparse_Label | B3-SparseQ-5%-d25 | 0.8166 | 0.8080 | 0.304 | 0.044 | 0.047 | 49.0 | 0.08 | 336.0 | -0.163 | +5.22 |
| Qual_Down_Len_Flat | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 0.7898 | 0.7686 | 0.380 | 0.246 | 0.222 | 10.0 | 0.67 | 120.9 | -0.063 | +1.87 |
| Qual_Down_Len_Flat | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 0.7560 | 0.7199 | 0.374 | 0.393 | 0.335 | 10.0 | 0.83 | 195.0 | -0.043 | -0.99 |
| Qual_Down_Len_Flat | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.9751 | 0.9728 | 0.087 | 0.003 | 0.000 | 0.0 | 0.00 | — | — | +20.86 |
| Qual_Flat_Len_Up | 0pct_Label | PD-Base | 0.7480 | 0.7444 | 0.140 | 0.120 | 0.129 | 0.0 | 1.00 | 40.2 | — | -0.07 |
| Qual_Flat_Len_Up | 0pct_Label | EWMA-PM | 0.7492 | 0.7454 | 0.140 | 0.118 | 0.129 | 0.0 | 1.00 | 38.8 | — | +0.00 |
| Qual_Flat_Len_Up | 0pct_Label | SignRun-EWMA | 0.7501 | 0.7462 | 0.141 | 0.117 | 0.132 | 0.0 | 1.00 | 37.6 | — | +0.09 |
| Qual_Flat_Len_Up | 0pct_Label | B1-LengthResid-NegOnly | 0.7520 | 0.7487 | 0.139 | 0.030 | 0.025 | 0.0 | 1.00 | 103.8 | -0.092 | +0.32 |
| Qual_Flat_Len_Up | 0pct_Label | B1-LengthResid-TwoSided | 0.7497 | 0.7460 | 0.138 | 0.036 | 0.030 | 0.0 | 1.00 | 57.7 | -0.095 | +0.13 |
| Qual_Flat_Len_Up | 0pct_Label | B1-LengthResid-ShuffledControl | 0.7472 | 0.7436 | 0.134 | 0.111 | 0.137 | 0.0 | 1.00 | 55.7 | -0.025 | -0.15 |
| Qual_Flat_Len_Up | Sparse_Label | B3-SparseQ-1%-d0 | 0.7326 | 0.7232 | 0.133 | 0.079 | 0.065 | 8.0 | 0.75 | 91.2 | -0.082 | -1.60 |
| Qual_Flat_Len_Up | Sparse_Label | B3-SparseQ-5%-d0 | 0.7487 | 0.7424 | 0.068 | 0.039 | 0.003 | 47.5 | 0.42 | 48.6 | -0.218 | -0.16 |
| Qual_Flat_Len_Up | Sparse_Label | B3-SparseQ-10%-d0 | 0.7458 | 0.7362 | 0.074 | 0.021 | 0.040 | 104.0 | 0.50 | 323.0 | -0.196 | -0.58 |
| Qual_Flat_Len_Up | Sparse_Label | B3-SparseQ-5%-d25 | 0.7453 | 0.7386 | 0.066 | 0.048 | 0.009 | 47.5 | 0.42 | 145.6 | -0.221 | -0.29 |
| Qual_Flat_Len_Up | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 0.7443 | 0.7392 | 0.159 | 0.108 | 0.133 | 10.0 | 0.83 | 43.7 | -0.106 | -0.39 |
| Qual_Flat_Len_Up | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 0.7487 | 0.7445 | 0.138 | 0.098 | 0.113 | 10.0 | 1.00 | 44.1 | -0.083 | -0.12 |
| Qual_Flat_Len_Up | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.8812 | 0.8782 | 0.020 | 0.016 | 0.012 | 0.0 | 1.00 | 156.2 | — | +13.28 |
| No_Change_Control_Frontier | 0pct_Label | PD-Base | 0.7488 | 0.7456 | 0.096 | 0.102 | 0.091 | 0.0 | 0.25 | 215.0 | — | -0.11 |
| No_Change_Control_Frontier | 0pct_Label | EWMA-PM | 0.7502 | 0.7468 | 0.108 | 0.109 | 0.104 | 0.0 | 0.50 | 244.3 | — | +0.00 |
| No_Change_Control_Frontier | 0pct_Label | SignRun-EWMA | 0.7513 | 0.7479 | 0.109 | 0.107 | 0.103 | 0.0 | 0.50 | 239.8 | — | +0.10 |
| No_Change_Control_Frontier | 0pct_Label | B1-LengthResid-NegOnly | 0.7498 | 0.7456 | 0.113 | 0.102 | 0.103 | 0.0 | 0.33 | 328.0 | -0.005 | -0.07 |
| No_Change_Control_Frontier | 0pct_Label | B1-LengthResid-TwoSided | 0.7487 | 0.7446 | 0.106 | 0.093 | 0.100 | 0.0 | 0.17 | 240.5 | -0.014 | -0.12 |
| No_Change_Control_Frontier | 0pct_Label | B1-LengthResid-ShuffledControl | 0.7484 | 0.7454 | 0.106 | 0.101 | 0.099 | 0.0 | 0.33 | 173.8 | -0.016 | -0.21 |
| No_Change_Control_Frontier | Sparse_Label | B3-SparseQ-1%-d0 | 0.7352 | 0.7269 | 0.101 | 0.084 | 0.094 | 8.0 | 0.17 | 10.5 | +0.002 | -1.50 |
| No_Change_Control_Frontier | Sparse_Label | B3-SparseQ-5%-d0 | 0.7484 | 0.7420 | 0.101 | 0.125 | 0.125 | 47.5 | 0.33 | 139.5 | -0.084 | -0.29 |
| No_Change_Control_Frontier | Sparse_Label | B3-SparseQ-10%-d0 | 0.7471 | 0.7381 | 0.117 | 0.066 | 0.059 | 104.0 | 0.17 | 347.5 | -0.143 | -0.50 |
| No_Change_Control_Frontier | Sparse_Label | B3-SparseQ-5%-d25 | 0.7451 | 0.7382 | 0.098 | 0.119 | 0.068 | 47.5 | 0.25 | 11.0 | -0.087 | -0.44 |
| No_Change_Control_Frontier | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 0.7488 | 0.7456 | 0.110 | 0.139 | 0.136 | 9.9 | 0.42 | 146.8 | -0.053 | -0.18 |
| No_Change_Control_Frontier | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 0.7485 | 0.7443 | 0.107 | 0.098 | 0.074 | 10.0 | 0.42 | 319.4 | -0.108 | -0.19 |
| No_Change_Control_Frontier | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.8839 | 0.8820 | 0.004 | 0.012 | 0.006 | 0.0 | 0.00 | — | — | +13.43 |
| No_Change_Control_SPROUT | 0pct_Label | PD-Base | 0.8521 | 0.8548 | 0.373 | 0.357 | 0.368 | 0.0 | 0.58 | 376.6 | — | -0.05 |
| No_Change_Control_SPROUT | 0pct_Label | EWMA-PM | 0.8544 | 0.8580 | 0.384 | 0.367 | 0.380 | 0.0 | 0.58 | 374.9 | — | +0.00 |
| No_Change_Control_SPROUT | 0pct_Label | SignRun-EWMA | 0.8523 | 0.8554 | 0.385 | 0.370 | 0.379 | 0.0 | 0.50 | 382.3 | — | -0.21 |
| No_Change_Control_SPROUT | 0pct_Label | B1-LengthResid-NegOnly | 0.8465 | 0.8522 | 0.389 | 0.416 | 0.414 | 0.0 | 0.67 | 332.0 | -0.012 | -0.71 |
| No_Change_Control_SPROUT | 0pct_Label | B1-LengthResid-TwoSided | 0.8505 | 0.8548 | 0.406 | 0.403 | 0.399 | 0.0 | 0.75 | 388.3 | -0.011 | -0.34 |
| No_Change_Control_SPROUT | 0pct_Label | B1-LengthResid-ShuffledControl | 0.8520 | 0.8554 | 0.360 | 0.347 | 0.407 | 0.0 | 0.58 | 401.3 | -0.023 | -0.30 |
| No_Change_Control_SPROUT | Sparse_Label | B3-SparseQ-1%-d0 | 0.8368 | 0.8342 | 0.454 | 0.177 | 0.112 | 9.5 | 0.08 | 49.0 | -0.104 | -1.55 |
| No_Change_Control_SPROUT | Sparse_Label | B3-SparseQ-5%-d0 | 0.8281 | 0.8267 | 0.248 | 0.198 | 0.151 | 49.0 | 0.17 | 321.0 | -0.090 | -2.38 |
| No_Change_Control_SPROUT | Sparse_Label | B3-SparseQ-10%-d0 | 0.8338 | 0.8325 | 0.317 | 0.279 | 0.289 | 107.0 | 0.33 | 362.0 | -0.069 | -1.86 |
| No_Change_Control_SPROUT | Sparse_Label | B3-SparseQ-5%-d25 | 0.8369 | 0.8371 | 0.304 | 0.269 | 0.204 | 49.0 | 0.17 | 415.5 | -0.037 | -1.55 |
| No_Change_Control_SPROUT | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 0.8457 | 0.8485 | 0.380 | 0.361 | 0.333 | 10.0 | 0.42 | 396.0 | +0.000 | -0.89 |
| No_Change_Control_SPROUT | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 0.8458 | 0.8482 | 0.374 | 0.436 | 0.452 | 10.0 | 0.58 | 336.1 | +0.021 | -0.76 |
| No_Change_Control_SPROUT | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.9798 | 0.9795 | 0.087 | 0.094 | 0.099 | 0.0 | 0.00 | — | — | +12.61 |
| Combined_Cost_And_Qual_Change | 0pct_Label | PD-Base | 0.7391 | 0.7317 | 0.096 | 0.162 | 0.138 | 0.0 | 1.00 | 87.4 | — | +0.23 |
| Combined_Cost_And_Qual_Change | 0pct_Label | EWMA-PM | 0.7368 | 0.7276 | 0.108 | 0.254 | 0.281 | 0.0 | 1.00 | 61.6 | — | +0.00 |
| Combined_Cost_And_Qual_Change | 0pct_Label | SignRun-EWMA | 0.7376 | 0.7283 | 0.109 | 0.263 | 0.277 | 0.0 | 1.00 | 59.7 | — | +0.09 |
| Combined_Cost_And_Qual_Change | 0pct_Label | B1-LengthResid-NegOnly | 0.7394 | 0.7307 | 0.113 | 0.120 | 0.097 | 0.0 | 1.00 | 109.8 | -0.062 | +0.27 |
| Combined_Cost_And_Qual_Change | 0pct_Label | B1-LengthResid-TwoSided | 0.7376 | 0.7287 | 0.106 | 0.123 | 0.103 | 0.0 | 1.00 | 103.7 | -0.057 | +0.16 |
| Combined_Cost_And_Qual_Change | 0pct_Label | B1-LengthResid-ShuffledControl | 0.7347 | 0.7257 | 0.106 | 0.274 | 0.271 | 0.0 | 1.00 | 74.9 | -0.019 | -0.17 |
| Combined_Cost_And_Qual_Change | Sparse_Label | B3-SparseQ-1%-d0 | 0.7217 | 0.7076 | 0.101 | 0.217 | 0.145 | 8.0 | 1.00 | 78.2 | -0.090 | -1.47 |
| Combined_Cost_And_Qual_Change | Sparse_Label | B3-SparseQ-5%-d0 | 0.7392 | 0.7288 | 0.101 | 0.099 | 0.029 | 47.5 | 0.83 | 153.6 | -0.230 | -0.00 |
| Combined_Cost_And_Qual_Change | Sparse_Label | B3-SparseQ-10%-d0 | 0.7411 | 0.7295 | 0.117 | 0.097 | 0.040 | 104.0 | 0.75 | 149.9 | -0.265 | +0.39 |
| Combined_Cost_And_Qual_Change | Sparse_Label | B3-SparseQ-5%-d25 | 0.7353 | 0.7243 | 0.098 | 0.146 | 0.041 | 47.5 | 0.92 | 124.4 | -0.229 | -0.02 |
| Combined_Cost_And_Qual_Change | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 0.7402 | 0.7332 | 0.110 | 0.197 | 0.174 | 10.0 | 1.00 | 60.8 | -0.225 | +0.36 |
| Combined_Cost_And_Qual_Change | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 0.7387 | 0.7302 | 0.107 | 0.197 | 0.186 | 10.0 | 1.00 | 74.6 | -0.167 | +0.35 |
| Combined_Cost_And_Qual_Change | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.8801 | 0.8765 | 0.004 | 0.001 | 0.000 | 0.0 | 0.00 | — | — | +14.38 |
| Temporary_Swap_300_600 | 0pct_Label | PD-Base | 0.7443 | 0.7392 | 0.096 | 0.102 | 0.091 | 0.0 | 1.00 | 120.2 | — | -0.06 |
| Temporary_Swap_300_600 | 0pct_Label | EWMA-PM | 0.7454 | 0.7399 | 0.108 | 0.109 | 0.104 | 0.0 | 1.00 | 92.5 | — | +0.00 |
| Temporary_Swap_300_600 | 0pct_Label | SignRun-EWMA | 0.7465 | 0.7411 | 0.109 | 0.107 | 0.103 | 0.0 | 0.92 | 82.2 | — | +0.11 |
| Temporary_Swap_300_600 | 0pct_Label | B1-LengthResid-NegOnly | 0.7467 | 0.7411 | 0.113 | 0.063 | 0.085 | 0.0 | 0.75 | 165.1 | -0.011 | +0.15 |
| Temporary_Swap_300_600 | 0pct_Label | B1-LengthResid-TwoSided | 0.7461 | 0.7408 | 0.106 | 0.059 | 0.082 | 0.0 | 0.67 | 133.4 | -0.015 | +0.12 |
| Temporary_Swap_300_600 | 0pct_Label | B1-LengthResid-ShuffledControl | 0.7445 | 0.7398 | 0.106 | 0.102 | 0.087 | 0.0 | 0.92 | 118.2 | -0.023 | -0.06 |
| Temporary_Swap_300_600 | Sparse_Label | B3-SparseQ-1%-d0 | 0.7308 | 0.7206 | 0.101 | 0.084 | 0.094 | 8.0 | 0.67 | 106.5 | +0.002 | -1.46 |
| Temporary_Swap_300_600 | Sparse_Label | B3-SparseQ-5%-d0 | 0.7425 | 0.7336 | 0.101 | 0.080 | 0.069 | 47.5 | 0.50 | 77.8 | -0.125 | -0.48 |
| Temporary_Swap_300_600 | Sparse_Label | B3-SparseQ-10%-d0 | 0.7446 | 0.7345 | 0.117 | 0.048 | 0.037 | 104.0 | 0.58 | 162.0 | -0.170 | -0.29 |
| Temporary_Swap_300_600 | Sparse_Label | B3-SparseQ-5%-d25 | 0.7413 | 0.7329 | 0.098 | 0.082 | 0.038 | 47.5 | 0.83 | 129.5 | -0.160 | -0.28 |
| Temporary_Swap_300_600 | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 0.7430 | 0.7373 | 0.110 | 0.085 | 0.057 | 9.5 | 1.00 | 94.4 | -0.237 | -0.17 |
| Temporary_Swap_300_600 | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 0.7452 | 0.7396 | 0.107 | 0.108 | 0.096 | 10.0 | 1.00 | 119.0 | -0.100 | -0.05 |
| Temporary_Swap_300_600 | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.8807 | 0.8774 | 0.004 | 0.001 | 0.006 | 0.0 | 0.00 | — | — | +13.62 |
| Qual_Down_Len_Down | 0pct_Label | PD-Base | 0.8417 | 0.8400 | 0.081 | 0.075 | 0.065 | 0.0 | 1.00 | 34.2 | — | +0.06 |
| Qual_Down_Len_Down | 0pct_Label | EWMA-PM | 0.8433 | 0.8422 | 0.076 | 0.068 | 0.070 | 0.0 | 1.00 | 43.8 | — | +0.00 |
| Qual_Down_Len_Down | 0pct_Label | SignRun-EWMA | 0.8407 | 0.8388 | 0.076 | 0.069 | 0.069 | 0.0 | 1.00 | 63.8 | — | -0.26 |
| Qual_Down_Len_Down | 0pct_Label | B1-LengthResid-NegOnly | 0.8351 | 0.8360 | 0.070 | 0.066 | 0.085 | 0.0 | 1.00 | 98.2 | +0.000 | -0.71 |
| Qual_Down_Len_Down | 0pct_Label | B1-LengthResid-TwoSided | 0.8475 | 0.8506 | 0.062 | 0.011 | 0.002 | 0.0 | 1.00 | 107.7 | -0.097 | +0.60 |
| Qual_Down_Len_Down | 0pct_Label | B1-LengthResid-ShuffledControl | 0.8411 | 0.8397 | 0.078 | 0.062 | 0.049 | 0.0 | 1.00 | 54.5 | -0.035 | -0.22 |
| Qual_Down_Len_Down | Sparse_Label | B3-SparseQ-1%-d0 | 0.8251 | 0.8175 | 0.089 | 0.075 | 0.056 | 9.5 | 1.00 | 105.3 | -0.054 | -1.48 |
| Qual_Down_Len_Down | Sparse_Label | B3-SparseQ-5%-d0 | 0.8235 | 0.8200 | 0.059 | 0.036 | 0.012 | 49.0 | 0.58 | 184.6 | -0.183 | -1.48 |
| Qual_Down_Len_Down | Sparse_Label | B3-SparseQ-10%-d0 | 0.8282 | 0.8245 | 0.072 | 0.022 | 0.001 | 107.0 | 0.42 | 141.6 | -0.139 | -1.24 |
| Qual_Down_Len_Down | Sparse_Label | B3-SparseQ-5%-d25 | 0.8320 | 0.8300 | 0.030 | 0.019 | 0.002 | 49.0 | 0.50 | 279.5 | -0.173 | -0.73 |
| Qual_Down_Len_Down | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 0.8338 | 0.8315 | 0.086 | 0.068 | 0.065 | 10.0 | 1.00 | 81.6 | -0.136 | -1.11 |
| Qual_Down_Len_Down | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 0.8391 | 0.8386 | 0.069 | 0.036 | 0.037 | 10.0 | 0.83 | 57.0 | -0.202 | -0.39 |
| Qual_Down_Len_Down | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.9785 | 0.9776 | 0.022 | 0.000 | 0.000 | 0.0 | 0.00 | — | — | +13.71 |

### 1.4 Recovery Analysis on `Temporary_Swap_300_600` (`[300, 600)` Swap, `[600, 1000)` Revert)

| track | method | q_all | q_mid | q_rev | share_pre | share_mid | share_post600 | dq_mstar | pareto_EWMA(pp) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0pct_Label | PD-Base | 0.7443 | 0.7508 | 0.7304 | 0.096 | 0.102 | 0.091 | — | -0.06 |
| 0pct_Label | EWMA-PM | 0.7454 | 0.7497 | 0.7325 | 0.108 | 0.109 | 0.104 | — | +0.00 |
| 0pct_Label | SignRun-EWMA | 0.7465 | 0.7503 | 0.7342 | 0.109 | 0.107 | 0.103 | — | +0.11 |
| 0pct_Label | B1-LengthResid-NegOnly | 0.7467 | 0.7531 | 0.7321 | 0.113 | 0.063 | 0.085 | -0.011 | +0.15 |
| 0pct_Label | B1-LengthResid-TwoSided | 0.7461 | 0.7489 | 0.7348 | 0.106 | 0.059 | 0.082 | -0.015 | +0.12 |
| 0pct_Label | B1-LengthResid-ShuffledControl | 0.7445 | 0.7514 | 0.7310 | 0.106 | 0.102 | 0.087 | -0.023 | -0.06 |
| Sparse_Label | B3-SparseQ-1%-d0 | 0.7308 | 0.7253 | 0.7171 | 0.101 | 0.084 | 0.094 | +0.002 | -1.46 |
| Sparse_Label | B3-SparseQ-5%-d0 | 0.7425 | 0.7328 | 0.7342 | 0.101 | 0.080 | 0.069 | -0.125 | -0.48 |
| Sparse_Label | B3-SparseQ-10%-d0 | 0.7446 | 0.7356 | 0.7338 | 0.117 | 0.048 | 0.037 | -0.170 | -0.29 |
| Sparse_Label | B3-SparseQ-5%-d25 | 0.7413 | 0.7339 | 0.7321 | 0.098 | 0.082 | 0.038 | -0.160 | -0.28 |
| Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 0.7430 | 0.7531 | 0.7254 | 0.110 | 0.085 | 0.057 | -0.237 | -0.17 |
| Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 0.7452 | 0.7486 | 0.7329 | 0.107 | 0.108 | 0.096 | -0.100 | -0.05 |
| Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.8807 | 0.8767 | 0.8779 | 0.004 | 0.001 | 0.006 | — | +13.62 |

---

## 2. Part 2 — Stationary ID & LODO Dev Streams (`SPROUT`, `Frontier Dev25`, `FusionBench`, `RouterBench`)

### 2.1 Overall Scaling Across All 4 Dev Benchmarks (`0%` vs `1%/5%/10%` Delayed `d=0, 25, 100`)

| track | method | labels/1k | q_all | id_q | ood_q | mean_br | pareto_EWMA(pp) | $saved%_EWMA | $/1k_saved | pareto_PD(pp) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0pct_Label | PD-Base | 0.0 | 0.6889 | 0.7452 | 0.4583 | 0.9898 | -0.11 | -3.90 | +0.093 | +0.00 |
| 0pct_Label | EWMA-PM | 0.0 | 0.6902 | 0.7468 | 0.4582 | 0.9893 | +0.00 | +0.00 | +0.000 | +0.11 |
| 0pct_Label | SignRun-EWMA | 0.0 | 0.6899 | 0.7466 | 0.4582 | 0.9904 | -0.02 | -2.64 | -0.026 | +0.10 |
| 0pct_Label | B1-LengthResid-NegOnly | 0.0 | 0.6886 | 0.7540 | 0.4231 | 0.9876 | -0.21 | -16.65 | -0.605 | -0.14 |
| 0pct_Label | B1-LengthResid-TwoSided | 0.0 | 0.6897 | 0.7530 | 0.4307 | 0.9893 | -0.09 | -16.90 | -0.622 | -0.03 |
| 0pct_Label | B1-LengthResid-ShuffledControl | 0.0 | 0.6902 | 0.7547 | 0.4285 | 0.9886 | +0.01 | +0.24 | -0.023 | +0.07 |
| Sparse_Label | B3-SparseQ-1%-d0 | 11.4 | 0.6801 | 0.7329 | 0.4609 | 0.9470 | -0.84 | -27.74 | -0.446 | -0.71 |
| Sparse_Label | B3-SparseQ-1%-d25 | 11.4 | 0.6807 | 0.7332 | 0.4610 | 0.9573 | -0.78 | -23.57 | -0.453 | -0.66 |
| Sparse_Label | B3-SparseQ-1%-d100 | 11.4 | 0.6812 | 0.7337 | 0.4628 | 0.9541 | -0.72 | -22.69 | -0.330 | -0.59 |
| Sparse_Label | B3-SparseQ-5%-d0 | 49.8 | 0.6739 | 0.7282 | 0.4486 | 0.9745 | -1.54 | -38.27 | -0.541 | -1.41 |
| Sparse_Label | B3-SparseQ-5%-d25 | 49.8 | 0.6723 | 0.7254 | 0.4494 | 0.9701 | -1.64 | -34.01 | -0.195 | -1.52 |
| Sparse_Label | B3-SparseQ-5%-d100 | 49.8 | 0.6767 | 0.7284 | 0.4584 | 0.9765 | -1.18 | -30.79 | -0.549 | -1.05 |
| Sparse_Label | B3-SparseQ-10%-d0 | 97.9 | 0.6713 | 0.7251 | 0.4492 | 0.9579 | -1.73 | -41.00 | -0.669 | -1.61 |
| Sparse_Label | B3-SparseQ-10%-d25 | 97.9 | 0.6735 | 0.7254 | 0.4569 | 0.9634 | -1.49 | -29.59 | -0.489 | -1.36 |
| Sparse_Label | B3-SparseQ-10%-d100 | 97.9 | 0.6771 | 0.7298 | 0.4590 | 0.9687 | -1.21 | -31.68 | -0.495 | -1.10 |
| Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 10.0 | 0.6789 | 0.7378 | 0.4334 | 0.9781 | -1.05 | -23.53 | -0.567 | -0.98 |
| Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 10.0 | 0.6771 | 0.7410 | 0.4171 | 0.9709 | -1.21 | -35.52 | -1.065 | -1.14 |
| Sparse_Label | B3-AlertTriggered-SparseQ-d100 | 10.0 | 0.6797 | 0.7414 | 0.4252 | 0.9796 | -0.98 | -24.84 | -0.573 | -0.92 |
| Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.0 | 0.8744 | 0.9050 | 0.7484 | 0.8804 | +19.08 | — | — | +19.20 |

### 2.2 Token-Bearing Benchmarks (`SPROUT`, `Frontier Dev25`, `FusionBench`) — `B1` vs `AlertTriggered-SparseQ (<= 1%)` vs Uniform `B3`

| track | method | labels/1k | q_all | mean_br | pareto_EWMA(pp) | $saved%_EWMA | $/1k_saved |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0pct_Label | PD-Base | 0.0 | 0.6894 | 0.9882 | -0.06 | -2.62 | +0.138 |
| 0pct_Label | EWMA-PM | 0.0 | 0.6903 | 0.9881 | +0.00 | +0.00 | +0.000 |
| 0pct_Label | SignRun-EWMA | 0.0 | 0.6897 | 0.9891 | -0.05 | -3.95 | -0.038 |
| 0pct_Label | B1-LengthResid-NegOnly | 0.0 | 0.6886 | 0.9876 | -0.21 | -16.65 | -0.605 |
| 0pct_Label | B1-LengthResid-TwoSided | 0.0 | 0.6897 | 0.9893 | -0.09 | -16.90 | -0.622 |
| 0pct_Label | B1-LengthResid-ShuffledControl | 0.0 | 0.6902 | 0.9886 | +0.01 | +0.24 | -0.023 |
| Sparse_Label | B3-SparseQ-1%-d0 | 10.5 | 0.6803 | 0.9625 | -0.93 | -35.68 | -0.596 |
| Sparse_Label | B3-SparseQ-1%-d25 | 10.5 | 0.6800 | 0.9677 | -0.94 | -31.48 | -0.613 |
| Sparse_Label | B3-SparseQ-1%-d100 | 10.5 | 0.6803 | 0.9693 | -0.89 | -31.31 | -0.459 |
| Sparse_Label | B3-SparseQ-5%-d0 | 49.7 | 0.6747 | 0.9865 | -1.55 | -41.74 | -0.713 |
| Sparse_Label | B3-SparseQ-5%-d25 | 49.7 | 0.6742 | 0.9820 | -1.51 | -29.30 | -0.182 |
| Sparse_Label | B3-SparseQ-5%-d100 | 49.7 | 0.6761 | 0.9843 | -1.29 | -37.58 | -0.754 |
| Sparse_Label | B3-SparseQ-10%-d0 | 98.7 | 0.6726 | 0.9825 | -1.73 | -48.04 | -0.983 |
| Sparse_Label | B3-SparseQ-10%-d25 | 98.7 | 0.6739 | 0.9785 | -1.59 | -36.77 | -0.730 |
| Sparse_Label | B3-SparseQ-10%-d100 | 98.7 | 0.6778 | 0.9819 | -1.23 | -33.86 | -0.657 |
| Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 10.0 | 0.6789 | 0.9781 | -1.05 | -23.53 | -0.567 |
| Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 10.0 | 0.6771 | 0.9709 | -1.21 | -35.52 | -1.065 |
| Sparse_Label | B3-AlertTriggered-SparseQ-d100 | 10.0 | 0.6797 | 0.9796 | -0.98 | -24.84 | -0.573 |
| Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.0 | 0.8666 | 0.9546 | +17.84 | — | — |

### 2.3 ID vs. LODO Regime Breakdown (All 4 Benchmarks)

| regime | track | method | labels/1k | q_all | mean_br | pareto_EWMA(pp) | $saved%_EWMA | $/1k_saved |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ID | 0pct_Label | PD-Base | 0.0 | 0.7507 | 0.9852 | -0.14 | -7.79 | -0.106 |
| ID | 0pct_Label | EWMA-PM | 0.0 | 0.7523 | 0.9867 | +0.00 | +0.00 | +0.000 |
| ID | 0pct_Label | SignRun-EWMA | 0.0 | 0.7518 | 0.9879 | -0.05 | -5.07 | +0.001 |
| ID | 0pct_Label | B1-LengthResid-NegOnly | 0.0 | 0.7580 | 0.9842 | -0.05 | -1.39 | -0.053 |
| ID | 0pct_Label | B1-LengthResid-TwoSided | 0.0 | 0.7588 | 0.9842 | +0.00 | -3.89 | -0.185 |
| ID | 0pct_Label | B1-LengthResid-ShuffledControl | 0.0 | 0.7583 | 0.9841 | -0.00 | +0.96 | +0.079 |
| ID | Sparse_Label | B3-SparseQ-1%-d0 | 11.4 | 0.7410 | 0.9380 | -1.02 | -19.47 | +0.079 |
| ID | Sparse_Label | B3-SparseQ-1%-d25 | 11.4 | 0.7431 | 0.9497 | -0.75 | -9.68 | +0.119 |
| ID | Sparse_Label | B3-SparseQ-1%-d100 | 11.4 | 0.7424 | 0.9532 | -0.85 | -14.03 | +0.075 |
| ID | Sparse_Label | B3-SparseQ-5%-d0 | 49.8 | 0.7366 | 0.9739 | -1.47 | -40.18 | -0.355 |
| ID | Sparse_Label | B3-SparseQ-5%-d25 | 49.8 | 0.7357 | 0.9678 | -1.59 | -31.32 | -0.177 |
| ID | Sparse_Label | B3-SparseQ-5%-d100 | 49.8 | 0.7398 | 0.9735 | -1.17 | -39.58 | -0.937 |
| ID | Sparse_Label | B3-SparseQ-10%-d0 | 97.9 | 0.7319 | 0.9377 | -1.69 | -49.25 | -0.643 |
| ID | Sparse_Label | B3-SparseQ-10%-d25 | 97.9 | 0.7343 | 0.9429 | -1.56 | -36.20 | -0.544 |
| ID | Sparse_Label | B3-SparseQ-10%-d100 | 97.9 | 0.7370 | 0.9569 | -1.43 | -52.94 | -0.872 |
| ID | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 10.0 | 0.7475 | 0.9730 | -1.06 | -13.96 | -0.086 |
| ID | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 9.9 | 0.7458 | 0.9541 | -1.09 | -32.86 | -0.790 |
| ID | Sparse_Label | B3-AlertTriggered-SparseQ-d100 | 9.9 | 0.7489 | 0.9715 | -0.83 | -30.50 | -0.493 |
| ID | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.0 | 0.9085 | 0.8487 | +16.37 | — | — |
| LODO | 0pct_Label | PD-Base | 0.0 | 0.6272 | 0.9944 | -0.08 | -0.00 | +0.291 |
| LODO | 0pct_Label | EWMA-PM | 0.0 | 0.6281 | 0.9919 | +0.00 | +0.00 | +0.000 |
| LODO | 0pct_Label | SignRun-EWMA | 0.0 | 0.6281 | 0.9928 | +0.02 | -0.20 | -0.053 |
| LODO | 0pct_Label | B1-LengthResid-NegOnly | 0.0 | 0.6192 | 0.9911 | -0.36 | -31.91 | -1.157 |
| LODO | 0pct_Label | B1-LengthResid-TwoSided | 0.0 | 0.6206 | 0.9944 | -0.18 | -29.91 | -1.059 |
| LODO | 0pct_Label | B1-LengthResid-ShuffledControl | 0.0 | 0.6221 | 0.9931 | +0.02 | -0.49 | -0.125 |
| LODO | Sparse_Label | B3-SparseQ-1%-d0 | 11.4 | 0.6192 | 0.9560 | -0.65 | -34.98 | -0.906 |
| LODO | Sparse_Label | B3-SparseQ-1%-d25 | 11.4 | 0.6184 | 0.9649 | -0.81 | -35.73 | -0.953 |
| LODO | Sparse_Label | B3-SparseQ-1%-d100 | 11.4 | 0.6201 | 0.9550 | -0.59 | -31.35 | -0.734 |
| LODO | Sparse_Label | B3-SparseQ-5%-d0 | 49.8 | 0.6113 | 0.9750 | -1.61 | -36.04 | -0.759 |
| LODO | Sparse_Label | B3-SparseQ-5%-d25 | 49.8 | 0.6088 | 0.9723 | -1.68 | -37.16 | -0.216 |
| LODO | Sparse_Label | B3-SparseQ-5%-d100 | 49.8 | 0.6135 | 0.9794 | -1.19 | -20.53 | -0.096 |
| LODO | Sparse_Label | B3-SparseQ-10%-d0 | 97.9 | 0.6106 | 0.9781 | -1.78 | -31.09 | -0.700 |
| LODO | Sparse_Label | B3-SparseQ-10%-d25 | 97.9 | 0.6127 | 0.9839 | -1.42 | -24.07 | -0.444 |
| LODO | Sparse_Label | B3-SparseQ-10%-d100 | 97.9 | 0.6172 | 0.9805 | -0.99 | -6.88 | -0.054 |
| LODO | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 10.0 | 0.6103 | 0.9831 | -1.04 | -33.09 | -1.047 |
| LODO | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 10.0 | 0.6085 | 0.9876 | -1.33 | -38.18 | -1.340 |
| LODO | Sparse_Label | B3-AlertTriggered-SparseQ-d100 | 10.0 | 0.6104 | 0.9878 | -1.13 | -18.06 | -0.669 |
| LODO | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.0 | 0.8402 | 0.9122 | +21.79 | — | — |

### 2.4 Per-Dataset x Regime Snapshot (Key `0%` vs `B1` vs `B3` Comparators)

| dataset | regime | track | method | lbl | q_all | mean_br | pareto_EWMA(pp) | $saved%_EWMA | $/1k_saved |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| SPROUT | ID | 0pct_Label | PD-Base | 0.0 | 0.8502 | 0.9916 | -0.08 | -1.25 | -0.011 |
| SPROUT | ID | 0pct_Label | EWMA-PM | 0.0 | 0.8513 | 0.9938 | +0.00 | +0.00 | +0.000 |
| SPROUT | ID | 0pct_Label | SignRun-EWMA | 0.0 | 0.8507 | 0.9943 | -0.03 | -0.46 | -0.005 |
| SPROUT | ID | 0pct_Label | B1-LengthResid-NegOnly | 0.0 | 0.8507 | 0.9919 | -0.18 | -4.72 | -0.054 |
| SPROUT | ID | 0pct_Label | B1-LengthResid-TwoSided | 0.0 | 0.8536 | 0.9927 | +0.13 | +2.06 | +0.024 |
| SPROUT | ID | 0pct_Label | B1-LengthResid-ShuffledControl | 0.0 | 0.8528 | 0.9942 | +0.05 | +0.57 | +0.008 |
| SPROUT | ID | Sparse_Label | B3-SparseQ-1%-d0 | 10.0 | 0.8375 | 0.9649 | -1.24 | -27.03 | -0.256 |
| SPROUT | ID | Sparse_Label | B3-SparseQ-5%-d0 | 48.5 | 0.8311 | 0.9975 | -2.14 | -50.75 | -0.473 |
| SPROUT | ID | Sparse_Label | B3-SparseQ-5%-d25 | 48.5 | 0.8298 | 0.9833 | -2.11 | -52.17 | -0.453 |
| SPROUT | ID | Sparse_Label | B3-SparseQ-5%-d100 | 48.5 | 0.8372 | 0.9820 | -1.27 | -24.43 | -0.240 |
| SPROUT | ID | Sparse_Label | B3-SparseQ-10%-d0 | 95.0 | 0.8282 | 0.9926 | -2.14 | -46.30 | -0.409 |
| SPROUT | ID | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 10.0 | 0.8340 | 0.9685 | -1.62 | -37.78 | -0.344 |
| SPROUT | ID | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 10.0 | 0.8317 | 0.9103 | -1.62 | -38.10 | -0.330 |
| SPROUT | ID | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.0 | 0.9761 | 0.9371 | +12.48 | — | — |
| SPROUT | LODO | 0pct_Label | PD-Base | 0.0 | 0.8527 | 0.9982 | -0.20 | -4.03 | -0.051 |
| SPROUT | LODO | 0pct_Label | EWMA-PM | 0.0 | 0.8559 | 0.9950 | +0.00 | +0.00 | +0.000 |
| SPROUT | LODO | 0pct_Label | SignRun-EWMA | 0.0 | 0.8543 | 0.9947 | -0.08 | -1.88 | -0.023 |
| SPROUT | LODO | 0pct_Label | B1-LengthResid-NegOnly | 0.0 | 0.8570 | 0.9953 | +0.15 | +4.86 | +0.062 |
| SPROUT | LODO | 0pct_Label | B1-LengthResid-TwoSided | 0.0 | 0.8546 | 0.9961 | -0.13 | -4.27 | -0.054 |
| SPROUT | LODO | 0pct_Label | B1-LengthResid-ShuffledControl | 0.0 | 0.8548 | 0.9947 | +0.07 | +4.50 | +0.057 |
| SPROUT | LODO | Sparse_Label | B3-SparseQ-1%-d0 | 10.0 | 0.8472 | 0.9833 | -0.91 | -22.91 | -0.270 |
| SPROUT | LODO | Sparse_Label | B3-SparseQ-5%-d0 | 48.5 | 0.8420 | 0.9728 | -1.33 | -45.07 | -0.465 |
| SPROUT | LODO | Sparse_Label | B3-SparseQ-5%-d25 | 48.5 | 0.8357 | 0.9728 | -1.54 | -41.38 | -0.405 |
| SPROUT | LODO | Sparse_Label | B3-SparseQ-5%-d100 | 48.5 | 0.8458 | 0.9693 | -0.60 | -9.37 | -0.105 |
| SPROUT | LODO | Sparse_Label | B3-SparseQ-10%-d0 | 95.0 | 0.8421 | 0.9676 | -1.26 | -26.90 | -0.324 |
| SPROUT | LODO | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 10.0 | 0.8544 | 0.9816 | -0.15 | -3.73 | -0.050 |
| SPROUT | LODO | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 10.0 | 0.8501 | 0.9816 | -0.51 | -11.99 | -0.151 |
| SPROUT | LODO | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.0 | 0.9796 | 0.9430 | +12.57 | — | — |
| Frontier_Dev25 | ID | 0pct_Label | PD-Base | 0.0 | 0.7332 | 0.9580 | -0.18 | -7.50 | -0.394 |
| Frontier_Dev25 | ID | 0pct_Label | EWMA-PM | 0.0 | 0.7353 | 0.9612 | +0.00 | +0.00 | +0.000 |
| Frontier_Dev25 | ID | 0pct_Label | SignRun-EWMA | 0.0 | 0.7354 | 0.9653 | +0.01 | +0.28 | +0.019 |
| Frontier_Dev25 | ID | 0pct_Label | B1-LengthResid-NegOnly | 0.0 | 0.7337 | 0.9622 | -0.18 | -3.06 | -0.108 |
| Frontier_Dev25 | ID | 0pct_Label | B1-LengthResid-TwoSided | 0.0 | 0.7341 | 0.9620 | -0.14 | -12.71 | -0.581 |
| Frontier_Dev25 | ID | 0pct_Label | B1-LengthResid-ShuffledControl | 0.0 | 0.7340 | 0.9603 | -0.16 | +4.15 | +0.228 |
| Frontier_Dev25 | ID | Sparse_Label | B3-SparseQ-1%-d0 | 7.0 | 0.7327 | 0.8857 | -0.09 | +0.22 | +0.719 |
| Frontier_Dev25 | ID | Sparse_Label | B3-SparseQ-5%-d0 | 53.5 | 0.7300 | 0.9705 | -0.39 | -14.54 | -0.559 |
| Frontier_Dev25 | ID | Sparse_Label | B3-SparseQ-5%-d25 | 53.5 | 0.7309 | 0.9557 | -0.32 | +1.95 | +0.108 |
| Frontier_Dev25 | ID | Sparse_Label | B3-SparseQ-5%-d100 | 53.5 | 0.7242 | 0.9662 | -1.12 | -82.41 | -2.891 |
| Frontier_Dev25 | ID | Sparse_Label | B3-SparseQ-10%-d0 | 109.5 | 0.7301 | 0.9458 | -0.47 | -80.51 | -2.666 |
| Frontier_Dev25 | ID | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 10.0 | 0.7291 | 0.9585 | -0.64 | -3.81 | +0.124 |
| Frontier_Dev25 | ID | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 9.8 | 0.7291 | 0.9643 | -0.59 | -27.61 | -1.249 |
| Frontier_Dev25 | ID | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.0 | 0.8739 | 0.8873 | +14.10 | — | — |
| Frontier_Dev25 | LODO | 0pct_Label | PD-Base | 0.0 | 0.4878 | 0.9935 | +0.64 | +22.01 | +1.296 |
| Frontier_Dev25 | LODO | 0pct_Label | EWMA-PM | 0.0 | 0.4811 | 0.9888 | +0.00 | +0.00 | +0.000 |
| Frontier_Dev25 | LODO | 0pct_Label | SignRun-EWMA | 0.0 | 0.4803 | 0.9898 | -0.08 | -6.15 | -0.214 |
| Frontier_Dev25 | LODO | 0pct_Label | B1-LengthResid-NegOnly | 0.0 | 0.4694 | 0.9877 | -1.27 | -99.15 | -3.534 |
| Frontier_Dev25 | LODO | 0pct_Label | B1-LengthResid-TwoSided | 0.0 | 0.4708 | 0.9875 | -1.13 | -92.92 | -3.130 |
| Frontier_Dev25 | LODO | 0pct_Label | B1-LengthResid-ShuffledControl | 0.0 | 0.4801 | 0.9882 | -0.07 | -10.63 | -0.437 |
| Frontier_Dev25 | LODO | Sparse_Label | B3-SparseQ-1%-d0 | 7.0 | 0.4682 | 0.9941 | -1.35 | -104.77 | -3.450 |
| Frontier_Dev25 | LODO | Sparse_Label | B3-SparseQ-5%-d0 | 53.5 | 0.4723 | 0.9987 | -1.13 | -40.57 | -1.695 |
| Frontier_Dev25 | LODO | Sparse_Label | B3-SparseQ-5%-d25 | 53.5 | 0.4689 | 0.9872 | -1.27 | -1.73 | -0.103 |
| Frontier_Dev25 | LODO | Sparse_Label | B3-SparseQ-5%-d100 | 53.5 | 0.4672 | 1.0000 | -1.36 | -5.80 | -0.265 |
| Frontier_Dev25 | LODO | Sparse_Label | B3-SparseQ-10%-d0 | 109.5 | 0.4599 | 0.9953 | -2.11 | -69.00 | -2.732 |
| Frontier_Dev25 | LODO | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 10.0 | 0.4519 | 0.9677 | -2.90 | -165.84 | -5.144 |
| Frontier_Dev25 | LODO | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 10.0 | 0.4547 | 0.9973 | -2.57 | -158.22 | -5.077 |
| Frontier_Dev25 | LODO | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.0 | 0.6640 | 0.9883 | +18.58 | — | — |
| FusionBench | ID | 0pct_Label | PD-Base | 0.0 | 0.6848 | 0.9976 | -0.27 | -21.26 | -0.010 |
| FusionBench | ID | 0pct_Label | EWMA-PM | 0.0 | 0.6877 | 0.9983 | +0.00 | +0.00 | +0.000 |
| FusionBench | ID | 0pct_Label | SignRun-EWMA | 0.0 | 0.6863 | 0.9986 | -0.19 | -20.11 | -0.009 |
| FusionBench | ID | 0pct_Label | B1-LengthResid-NegOnly | 0.0 | 0.6896 | 0.9984 | +0.20 | +3.62 | +0.004 |
| FusionBench | ID | 0pct_Label | B1-LengthResid-TwoSided | 0.0 | 0.6888 | 0.9981 | +0.01 | -1.02 | +0.003 |
| FusionBench | ID | 0pct_Label | B1-LengthResid-ShuffledControl | 0.0 | 0.6882 | 0.9977 | +0.11 | -1.83 | +0.000 |
| FusionBench | ID | Sparse_Label | B3-SparseQ-1%-d0 | 14.5 | 0.6745 | 0.9473 | -1.30 | -27.42 | -0.015 |
| FusionBench | ID | Sparse_Label | B3-SparseQ-5%-d0 | 47.0 | 0.6704 | 0.9795 | -1.58 | -73.77 | -0.032 |
| FusionBench | ID | Sparse_Label | B3-SparseQ-5%-d25 | 47.0 | 0.6722 | 0.9937 | -1.69 | -15.75 | -0.010 |
| FusionBench | ID | Sparse_Label | B3-SparseQ-5%-d100 | 47.0 | 0.6762 | 0.9902 | -1.15 | -12.40 | -0.007 |
| FusionBench | ID | Sparse_Label | B3-SparseQ-10%-d0 | 91.5 | 0.6682 | 0.9947 | -1.91 | -40.35 | -0.021 |
| FusionBench | ID | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 10.0 | 0.6794 | 0.9921 | -0.92 | +13.37 | +0.008 |
| FusionBench | ID | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 10.0 | 0.6765 | 0.9876 | -1.05 | — | — |
| FusionBench | ID | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.0 | 0.8702 | 0.9777 | +18.38 | — | — |
| FusionBench | LODO | 0pct_Label | PD-Base | 0.0 | 0.5277 | 0.9904 | -0.29 | -3.67 | -0.001 |
| FusionBench | LODO | 0pct_Label | EWMA-PM | 0.0 | 0.5303 | 0.9915 | +0.00 | +0.00 | +0.000 |
| FusionBench | LODO | 0pct_Label | SignRun-EWMA | 0.0 | 0.5309 | 0.9919 | +0.08 | +4.60 | +0.003 |
| FusionBench | LODO | 0pct_Label | B1-LengthResid-NegOnly | 0.0 | 0.5312 | 0.9903 | +0.04 | -1.43 | -0.000 |
| FusionBench | LODO | 0pct_Label | B1-LengthResid-TwoSided | 0.0 | 0.5364 | 0.9996 | +0.71 | +7.45 | +0.007 |
| FusionBench | LODO | 0pct_Label | B1-LengthResid-ShuffledControl | 0.0 | 0.5312 | 0.9964 | +0.06 | +4.66 | +0.004 |
| FusionBench | LODO | Sparse_Label | B3-SparseQ-1%-d0 | 14.5 | 0.5218 | 0.9995 | -0.72 | -28.07 | -0.013 |
| FusionBench | LODO | Sparse_Label | B3-SparseQ-5%-d0 | 47.0 | 0.5026 | 1.0000 | -2.73 | — | — |
| FusionBench | LODO | Sparse_Label | B3-SparseQ-5%-d25 | 47.0 | 0.5074 | 0.9995 | -2.12 | -62.98 | -0.031 |
| FusionBench | LODO | Sparse_Label | B3-SparseQ-5%-d100 | 47.0 | 0.5062 | 0.9978 | -2.25 | -87.65 | -0.037 |
| FusionBench | LODO | Sparse_Label | B3-SparseQ-10%-d0 | 91.5 | 0.5069 | 0.9988 | -2.52 | — | — |
| FusionBench | LODO | Sparse_Label | B3-AlertTriggered-SparseQ-d0 | 10.0 | 0.5245 | 1.0001 | -0.05 | +3.93 | +0.005 |
| FusionBench | LODO | Sparse_Label | B3-AlertTriggered-SparseQ-d25 | 10.0 | 0.5208 | 0.9840 | -0.90 | +29.49 | +0.020 |
| FusionBench | LODO | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.0 | 0.8360 | 0.9942 | +30.94 | — | — |
| RouterBench | ID | 0pct_Label | PD-Base | 0.0 | 0.7345 | 0.9934 | -0.05 | -1.14 | -0.008 |
| RouterBench | ID | 0pct_Label | EWMA-PM | 0.0 | 0.7348 | 0.9937 | +0.00 | +0.00 | +0.000 |
| RouterBench | ID | 0pct_Label | SignRun-EWMA | 0.0 | 0.7348 | 0.9937 | +0.00 | +0.00 | +0.000 |
| RouterBench | ID | Sparse_Label | B3-SparseQ-1%-d0 | 14.0 | 0.7195 | 0.9542 | -1.47 | -27.65 | -0.178 |
| RouterBench | ID | Sparse_Label | B3-SparseQ-5%-d0 | 50.0 | 0.7147 | 0.9482 | -1.75 | -38.46 | -0.194 |
| RouterBench | ID | Sparse_Label | B3-SparseQ-5%-d25 | 50.0 | 0.7101 | 0.9386 | -2.26 | -51.53 | -0.269 |
| RouterBench | ID | Sparse_Label | B3-SparseQ-5%-d100 | 50.0 | 0.7218 | 0.9557 | -1.15 | -25.49 | -0.145 |
| RouterBench | ID | Sparse_Label | B3-SparseQ-10%-d0 | 95.5 | 0.7012 | 0.8175 | -2.26 | -41.02 | -0.176 |
| RouterBench | ID | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.0 | 0.9139 | 0.5925 | +20.51 | — | — |
| RouterBench | LODO | 0pct_Label | PD-Base | 0.0 | 0.6405 | 0.9956 | -0.48 | -14.32 | -0.081 |
| RouterBench | LODO | 0pct_Label | EWMA-PM | 0.0 | 0.6450 | 0.9925 | +0.00 | +0.00 | +0.000 |
| RouterBench | LODO | 0pct_Label | SignRun-EWMA | 0.0 | 0.6468 | 0.9947 | +0.17 | +2.62 | +0.024 |
| RouterBench | LODO | Sparse_Label | B3-SparseQ-1%-d0 | 14.0 | 0.6396 | 0.8472 | +0.39 | +15.81 | +0.110 |
| RouterBench | LODO | Sparse_Label | B3-SparseQ-5%-d0 | 50.0 | 0.6284 | 0.9285 | -1.23 | -22.49 | -0.115 |
| RouterBench | LODO | Sparse_Label | B3-SparseQ-5%-d25 | 50.0 | 0.6230 | 0.9298 | -1.81 | -37.73 | -0.177 |
| RouterBench | LODO | Sparse_Label | B3-SparseQ-5%-d100 | 50.0 | 0.6349 | 0.9504 | -0.55 | -5.50 | -0.030 |
| RouterBench | LODO | Sparse_Label | B3-SparseQ-10%-d0 | 95.5 | 0.6334 | 0.9510 | -1.21 | -16.32 | -0.061 |
| RouterBench | LODO | Oracle_Diagnostic | [ORACLE: TrueQ_Outcome] | 0.0 | 0.8813 | 0.7232 | +25.08 | — | — |

---

## 3. Answers to Key Scientific Questions

1. **Does `B1-LengthResid` help or hurt on `C1` and on stationary/LODO streams vs shuffled control?**
   - **Stationary & LODO streams:** `B1-LengthResid` yields **no net gain** over `EWMA-PM` (`NegOnly`: `-0.206 pp`, `TwoSided`: `-0.091 pp`, vs `ShuffledControl`: `+0.011 pp`). Any penalty from lagged length residuals under stationarity/LODO adds noise or miscalibrates difficult-but-solvable prompts.
   - **`C1` silent substitutions:** `B1` is strictly a **heuristic verbosity detector**, not a quality detector. It helps when a downgrade increases length (`Qual_Down_Len_Up`, `Combined_Cost_And_Qual_Change`), is blind to equal-length collapses (`Qual_Down_Len_Flat`: `-34.1 pp` quality drop ignored), is blind in `NegOnly` mode to terse collapses (`Qual_Down_Len_Down`: `-26.6 pp` ignored unless `TwoSided` is enabled), and **actively hurts** on false-positive traps (`Qual_Up_Len_Up` `DeepSeek-V3 -> R1`: `TwoSided` `-0.33 pp` vs `EWMA-PM`; `Qual_Flat_Len_Up`: `+0.13 pp`).
2. **How does `B3` sparse delayed feedback scale from `0% -> 1% -> 5% -> 10%` across `d=0, 25, 100`, and does `B3-AlertTriggered-SparseQ (<= 1%)` beat `1%` uniform random?**
   - **Stationary/LODO (`Part 2`) — Unconditional `B3-SparseQ` hurts when `Q_hat` is already calibrated (`0% -> 10%`):** Across all 4 dev benchmarks (`ID` + `LODO`), `d=0` Pareto deltas vs `EWMA-PM` become *more negative* with higher label rates (`1%`: `-0.84 pp` -> `5%`: `-1.54 pp` -> `10%`: `-1.73 pp`; `-41.00%` matched-quality dollar savings at `10%`). Longer delay (`d=100`) slightly reduces this cold-death penalty (`5%`: `-1.54` at `d=0` -> `-1.64` at `d=25` -> `-1.18 pp` at `d=100`; `10%`: `-1.73` -> `-1.49` -> `-1.21 pp`), because delayed updates postpone premature arm lock-outs. The only stationary/LODO setting where sparse labels slightly help is `RouterBench LODO 1%-d0` (`+0.39 pp`, `+15.81%` dollar savings), where `Q_hat` has systematic OOD overestimation on `MBPP`.
   - **`C1` Non-Stationary Swaps & `B3-AlertTriggered-SparseQ (<= 1% cap)` vs `1%` uniform random:** On `C1`, unconditional `B3` shines on severe unheralded quality collapses (`Qual_Down_Len_Flat`: `+3.19 pp` at `1%`, `+4.78 pp` at `5%`, `+5.22 pp` at `5%-d25`), whereas `B3-AlertTriggered-SparseQ-d0` (`<= 1%` cap) beats `1%` uniform overall (`+0.00 pp` vs `-0.84 pp`) and specifically **resolves the `DeepSeek-V3 -> R1` sign-identifiability trap** (`+0.40 pp` vs `-0.33 pp` for `B1-TwoSided` and `-0.19 pp` for `1%` uniform) by routing `k=8` audit bursts to the shifting arm (`61–94` steps delay across length-shifting swaps). On stationary/LODO streams (`Part 2`), `AlertTriggered-SparseQ-d0` (`-1.05 pp`) and `1%` uniform (`-0.93 pp`) behave similarly because `LengthResidMonitor` still uses its `10`-label budget on benign length outliers.
