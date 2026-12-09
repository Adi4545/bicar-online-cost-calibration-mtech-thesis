# Experiment Report — `PROJECT OMEGA INFINITY` (Clean `X4_v2` & `X5_v2` Confirmation)

> **Post-review corrections (2026-12-09).** These corrections take precedence over the text below. Full details are in `thesis/mtech_thesis.md` §7.8, `CHANGES_2026-12-09.md` and `REPRODUCIBILITY.md`.
> - **`+1.64 pp` (BiCaR-Shared vs EWMA-PM) is one held-out-domain cell** (RouterBench Ridge, MBPP). Across all 4 matched-spend Pareto scenarios the mean is `−0.25 pp` and the median `−0.51 pp` (2/4 positive). Across 20 Suite-1 cells the mean is `+0.23 pp` and the median `+0.19 pp` (16/20 positive).
> - **Stationary "no difference" is inconclusive.** X4v2 EWMA-PM − None, n = 14 domains: held-out `+0.063 pp`, TOST p = `0.101` (±0.25) / `0.056` (±0.30); in-distribution `−0.070 pp`, TOST p = `0.260` / `0.206`. Equivalence is not shown.
> - **The held-out tariff-shift `+2.13 pp` is driven by `kandk`** (`+33.4 pp`). The median is `−0.11 pp`, and the mean without `kandk` is `−0.28 pp`. The in-distribution shift gain is robust (median `+0.84 pp`, 14/14 positive).
> - **Same-pipeline re-runs, not independent or blind.** Pinned-environment re-runs match the committed results exactly, while newer library versions drift. 4/8 dataset files are byte-identical on re-acquisition; the other 4/8 match on rows and content only. FusionBench and AutoBench were acquired later through the same pipeline, so they are not blind.
> - **The X5v2 "hard stop" is a hindsight-admission diagnostic** (it saw the bill before admitting a call). The deployable ex-ante cap (`src/routing/ex_ante_cap.py`, best variant max + EWMA) puts 0% (stationary) and 8.9% (5× hike) of traces over budget at bf = 0.30, with max spend/B of 1.031 (1.094 worst over all tested budgets). No tested ex-ante rule guarantees ≤ B.
> - **Offline LP oracle:** its quality matches the exact LP (900/900 feasible). Its printed B/b (1.000 / 0.822) was not measured; the measured minimum-cost optimal spend is 0.599 / 0.509.
> - **Citation:** arXiv:2604.08075 (Dual-Pool Token-Budget Routing) replaces an earlier arXiv listing that was withdrawn as its duplicate.



**Pre-Registration Amendment Lock:** [`prereg_v2_amendment.yaml`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/prereg_v2_amendment.yaml) (`commit bf631dd040f3a167e6e5e8840e96372a729d2e18`, committed prior to running `run_x4_v2_clean.py` and `run_x5_v2_clean.py`).  
**Fresh Zero-Overlap Evaluation Corpora:** `xRouteBench-Generic` (`4,323` rows, `18` models, `9` domains) + `LLMRouterBench-Untouched20` (`5,725` rows, `11` models, `6` domains), across fresh seeds `[404, 505, 606]`.

> **Protocol Remediation Notice (`DEV-01`–`DEV-07`):**  
> Legacy PR #2 runs (`e04_fresh_summary.json`, `e05_mechanism_summary.json`, `e04b_e05b_summary.json`) are **superseded/archived as exploratory** because PR #2's `E04` computed LODO budgets from source-training quantiles (inducing `kandk`/`squad` budget mismatch), collapsed ID evaluation to `n=2` family means, omitted LODO parity baselines (`HistGBR`, `Ridge`, `StaticLambda`, `Random2ModelMix`), and scaled `E05` `b_target` with `C_true`. All confirmatory numbers below come strictly from [`x4_v2_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/x4_v2_summary.json) (`11,700` rows, `5252.9 s`) and [`x5_v2_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/x5_v2_summary.json) (`4234.74 s`), with `"counterfactual": true` flags on all price-perturbation simulations.

---

## 1. Clean Confirmatory Experiment `X4_v2`: All 15 Domain Clusters & Ex-Ante Target Budgets

Fixes verified across raw per-domain curves ([`x4_v2_curves.csv`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/x4_v2_curves.csv)):
- On `LODO_Stationary` under ex-ante target budgets (`C_hat_target` only), `ExtraTrees|ValTuned|None` maintains `mean_br = 1.0351` (`max 1.0808`) on `kandk` and `0.9635` (`max 1.0141`) on `squad` (eliminating PR #2's collapse), and overall `mean_br = 0.9082` (`>1.05x` overrun `6.67%`).
- `gsm8k` (`LODO_Stationary`) drops out of the 15-domain common-spend intersection (`n=14` valid clusters) because `ValTuned|None` and `EWMA-PM` realize identical spend/quality (`mean_q = 0.7437, br = 0.3897`).

### 1.1 Matched-Spend Quality Contrasts & Equal-Quality Savings (`n <= 15` Domain Clusters)

See [`table1_fresh_lever_hierarchy.csv`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/tables/table1_fresh_lever_hierarchy.csv) and [`fig1_lever_hierarchy.png`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/figures/fig1_lever_hierarchy.png). Primary TOST margin is fixed at `±0.25 pp` (`±0.20 / ±0.30 pp` sensitivity reported alongside).

| Regime (`counterfactual`) | Contrast | `n` | Mean `dQ` (`pp`) | Median (`pp`) | `95% CI` (`pp`) | Wins | Wilcoxon `p` | TOST `p` (`±0.25` / `±0.20` / `±0.30`) | Eq-Qual Savings (`Coverage %`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `ID_Stationary` (`false`) | `E1`: `ExtraTrees vs BestSimple` | 13 | +0.8872 | +1.3173 | [-0.2042, 1.9172] | 8/13 | 0.1272 | 0.8534 / 0.8706 / 0.8345 | +12.75% (80.0%) |
| `ID_Stationary` (`false`) | `E2`: `ValTuned vs PDBase(0.02)` | 14 | -0.1868 | +0.0347 | [-0.6946, 0.2888] | 7/14 | 0.8077 | 0.4074 / 0.4805 / 0.3377 | +3.39% (89.3%) |
| `ID_Stationary` (`false`) | **`E3`: `EWMA-PM vs None`** | 14 | **-0.0701** | +0.0001 | [-0.6381, 0.3901] | 7/14 | 1.0000 | **0.2595** / 0.3201 / 0.2062 | -2.26% (99.2%) |
| `ID_Stationary` (`false`) | `E3b`: `BiCaR-Shared vs None` | 14 | +0.0603 | +0.0169 | [-0.1928, 0.3403] | 7/14 | 1.0000 | 0.1080 / 0.1778 / 0.0621 | -0.11% (100.0%) |
| `ID_Stationary` (`false`) | `E4`: Paired `(E1 - E2)` | 13 | +1.1243 | +0.7915 | [-0.1245, 2.4129] | 8/13 | 0.2734 | 0.8866 | — |
| `ID_Stationary` (`false`) | `ExtraTrees vs Random2ModelMix` | 14 | **+4.4987** | +2.1270 | [1.3142, 7.8658] | 10/14 | **0.0419** | 0.9852 | +23.02% (41.1%) |
| `LODO_Stationary` (`false`) | `E1`: `ExtraTrees vs BestSimple` | 14 | **+2.0079** | +0.6458 | [0.2255, 4.1411] | 9/14 | 0.1726 | 0.9415 / 0.9460 / 0.9366 | -7.86% (82.8%) |
| `LODO_Stationary` (`false`) | `E2`: `ValTuned vs PDBase(0.02)` | 14 | +0.0123 | +0.0312 | [-0.2797, 0.3267] | 7/14 | 1.0000 | 0.0817 / 0.1321 / **0.0485** | 0.00% (84.2%) |
| `LODO_Stationary` (`false`) | **`E3`: `EWMA-PM vs None`** | 14 | **+0.0625** | +0.0696 | [-0.2113, 0.3390] | 8/14 | 0.6257 | **0.1009** / 0.1710 / 0.0562 | +0.01% (94.7%) |
| `LODO_Stationary` (`false`) | `E3b`: `BiCaR-Shared vs None` | 14 | +0.3524 | +0.0393 | [-0.0766, 1.0117] | 9/14 | 0.4263 | 0.6246 / 0.6814 / 0.5646 | +5.85% (100.0%) |
| `LODO_Stationary` (`false`) | `E4`: Paired `(E1 - E2)` | 14 | **+1.9956** | +0.5653 | [0.2318, 4.1525] | 10/14 | 0.0676 | 0.9403 | — |
| `LODO_Stationary` (`false`) | `ExtraTrees vs HistGBR` | 14 | **+3.0432** | +1.4443 | [1.1916, 5.4192] | 13/14 | **0.0006** | 0.9858 | +19.88% (62.5%) |
| `LODO_Stationary` (`false`) | `ExtraTrees vs Random2ModelMix` | 14 | **+2.1360** | +1.3313 | [0.5949, 4.0252] | 11/14 | **0.0134** | 0.9720 | +6.06% (64.5%) |
| `LODO_Stationary` (`false`) | `ExtraTrees vs StaticLambda` | 12 | -0.0530 | +0.0477 | [-0.5773, 0.4498] | 6/12 | 0.9697 | 0.2395 | -13.32% (96.8%) |
| `ID_TariffShift` (`true`) | **`E3`: `EWMA-PM vs None`** | 14 | **+2.4432** | **+0.8377** | [0.7804, 4.9880] | **14/14** | **0.00012** | 0.9593 | **+8.46% (100.0%)** |
| `ID_TariffShift` (`true`) | `TariffInformed vs EWMA` | 15 | -0.4292 | -0.4174 | [-0.7606, -0.1353] | 4/15 | 0.0256 | 0.8590 | -2.66% (93.0%) |
| `LODO_TariffShift` (`true`) | `E1`: `ExtraTrees vs BestSimple` | 15 | +1.3173 | +0.0883 | [-0.5871, 3.8600] | 8/15 | 0.4543 | 0.8068 | -0.09% (85.0%) |
| `LODO_TariffShift` (`true`) | **`E3`: `EWMA-PM vs None`** | 14 | +2.1273 | **-0.1091** | [-1.2015, 7.5106] | 6/14 | 0.4263 | 0.7654 | -0.54% (86.3%) |
| `LODO_TariffShift` (`true`) | `TrueC [ORACLE] vs TariffInformed` | 15 | **+5.9255** | +0.7220 | [1.1434, 12.6592] | **13/15** | **0.00031** | 0.9594 | +7.33% (100.0%) |

### 1.2 Soft-Budget Safety Audit (`X4_v2`, [`table2_safety_and_switches.csv`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/tables/table2_safety_and_switches.csv))

- **`LODO_Stationary`:** `ExtraTrees|ValTuned|None` (`mean_br=0.9082, >1.05=6.67%, max=1.1612, fb=0.0352`) and `EWMA-PM` (`0.9046, 6.22%, max=1.2075, fb=0.0320`) preserve tight budget control, whereas `StaticLambda` overruns **`34.22%`** of traces (`mean_br=1.1835, max=10.7795`) and `Random2ModelMix_Paced` overruns `19.56%` (`max=2.0419`). `OfflineLP_TrueCQ_Exact [ORACLE]` maintains `max_trace_br = 1.0000` (`0%` overruns).
- **`LODO_TariffShift` (`counterfactual`):** Under `4x/0.25x` model tariff shocks, `EWMA-PM` cuts `>1.05x` overruns from `23.56%` (`None`, `max=5.4951`) down to **`10.22%`** (`max=1.5267`), whereas `StaticLambda` hits `32.44%` (`max=11.0262`).

---

## 2. Clean Mechanism & Hard-Stop Scope Experiment `X5_v2`

Across all **`15` LODO clusters × `3` seeds** with fixed nominal `C_true` and `b_nom` ([`x5_v2_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/x5_v2_summary.json), [`fig2_absorption_mechanism.png`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/figures/fig2_absorption_mechanism.png), [`fig3_budget_safety_tail.png`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/figures/fig3_budget_safety_tail.png)):

| `X5_v2` Scenario *(Counterfactual)* | `EWMA-PM` `dQ` (`p`, `maxBR`) | `BiCaR-Shared` `dQ` (`p`, `maxBR`) | `TariffInformed` `dQ` (`p`, `maxBR`) | `TrueC [ORACLE]` `dQ` (`p`) | `StaticLambda_Safe` `mean_br` (`>1.05x`, `maxBR`) |
|---|---:|---:|---:|---:|---:|
| `uniform_kappa_0.5` | +0.0672 (`1.000`, `1.166`) | +0.1319 (`0.542`, `1.161`) | -0.1479 (`0.326`, `1.404`) | +2.7557 (`0.194`) | 0.9401 (18.67%, 10.846) |
| `uniform_kappa_2.0` | -0.0397 (`0.855`, `1.567`) | +0.4001 (`0.463`, `1.165`) | +0.1129 (`0.194`, `1.404`) | +3.0172 (`0.042`) | **2.2606** (48.44%, **30.195**) |
| `uniform_kappa_4.0` | -0.0118 (`0.502`, `1.681`) | +0.6031 (`0.058`, `1.162`) | +0.3452 (`0.020`, `1.404`) | +3.2721 (`0.013`) | **2.6753** (60.44%, **33.978**) |
| `hetero_arm_sigma_0.25` | +0.0058 (`0.426`, `1.308`) | +0.3116 (`0.855`, `1.208`) | -0.0314 (`1.000`, `1.404`) | +2.9209 (`0.030`) | — |
| `hetero_arm_sigma_0.5` | +0.4138 (`0.855`, `1.402`) | +0.2650 (`0.804`, `1.438`) | +0.3794 (`0.542`, `1.404`) | +3.3320 (`0.217`) | — |
| `hetero_arm_sigma_1.0` | **+1.0350** (`0.0040`, `1.970`) | +0.3007 (`0.158`, `1.740`) | **+1.3836** (`0.0040`, `1.404`) | +4.4501 (`0.007`) | — |
| `iid_noise_sigma_0.25` | -0.0666 (`0.397`, `1.392`) | +0.2526 (`0.975`, `1.441`) | +0.1083 (`0.826`, `1.404`) | +3.0387 (`0.068`) | — |
| `iid_noise_sigma_0.5` | +0.0663 (`0.626`, `1.882`) | -0.0451 (`0.068`, `3.512`) | +0.4307 (`0.042`, `1.404`) | +3.4295 (`0.058`) | — |
| `iid_noise_sigma_1.0` | +0.4475 (`0.208`, `4.203`) | +0.0412 (`0.639`, `3.412`) | +1.2585 (`0.104`, `1.404`) | +4.2149 (`0.016`) | — |
| `active_hike_5x` | +0.2918 (`0.670`, `1.533`) | +0.4357 (`0.358`, `4.443`) | -0.1279 (`0.626`, `2.491`) | **+5.0391** (`0.013`) | — |
| `unselected_cut_015x` | +3.1378 (`0.068`, `1.218`) | +0.3571 (`0.735`, `1.150`) | **+4.1357** (`0.033`, `1.684`) | +4.9205 (`0.040`) | — |

### 2.1 Hindsight-Admission Diagnostic (formerly "Hard-Stop Budget Arm"; it admits a call only after seeing that call's realised bill, so it is not deployable; see the ex-ante cap in `review_fixes_2026-12-09/results/x5_exante_pinned/`)

When exhaustion halts remaining queries (`q = 0` after `spent + c_t > B_total`, where `c_t` is the **realised** bill, which is hindsight information). Note: the column labelled `bf = 0.30` was computed as `(b(0.20)+b(0.35))/2 = b(0.275)`:
- **`LODO_Stationary_HardStop` (`counterfactual: false`):** `None_Tuned_HS = 63.589 pp` (`97.06%` completion) vs `EWMA-PM_HS = 63.620 pp` (`97.37%`) vs `TariffInformed_HS = 63.561 pp` (`97.13%`) vs **`RepairedGuard_TrainP99_HS = 64.305 pp` (`98.92%`)** vs `TrueC_ORACLE_HS = 66.630 pp` (`99.25%`).
- **`ActiveHike5x_HardStop` (`counterfactual: true`):** `None_Tuned_HS = 59.606 pp` (`88.86%`) vs `EWMA-PM_HS = 61.817 pp` (`96.33%`) vs `TariffInformed_HS = 61.831 pp` (`96.35%`) vs **`RepairedGuard_TrainP99_HS = 62.257 pp` (`97.18%`)** vs `TrueC_ORACLE_HS = 66.562 pp` (`98.81%`).

---

## 3. Additional Verified Benchmarks (`X1`, `X2`, `E08/E09`, & Clean-Room Check)

- **`X1` Exact LP & Guard Repair ([`x1_repair_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/x1_repair_summary.json)):** `444/444` feasible LP problems achieve `max_trace_br = 1.00000000000025` (`16` infeasible flagged); under soft budgets `RepairedGuard_TrainP99` cuts `>1.05x` rate (`8.04% -> 6.30%`) but still reaches `2.7779x` max breach (confirming `Proposition 5`).
- **`X2` Retrospective Audit (`n=20` clusters, [`forensics_e02_x2_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/01_RESEARCH_INTELLIGENCE/forensics_e02_x2_summary.json)):** `EWMA-PM vs None | pd_damped = +0.0736 pp` (`tost_p = 0.0032` at `±0.30 pp`).
- **Timing & Memory ([`e08_e09_timing_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e08_e09_timing_summary.json)):** `0.21 ms/query` online router step (`3.83–9.76 ms/query` incl. TF-IDF/SVD features), `262.79 MB` peak RSS.
- **Figures & Reproduction:** All four `220-DPI` figures ([`fig1_lever_hierarchy.png`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/figures/fig1_lever_hierarchy.png), [`fig2_absorption_mechanism.png`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/figures/fig2_absorption_mechanism.png), [`fig3_budget_safety_tail.png`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/figures/fig3_budget_safety_tail.png), [`fig4_switch_decomposition.png`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/figures/fig4_switch_decomposition.png) showing `X4_v2` equal-quality savings %) are regenerated from `x4_v2_summary.json`/`x5_v2_summary.json`, and verified to `< 1e-9` via the `X3` Spot Reproduction Check (`reproduce_omega_infinity.py`).
