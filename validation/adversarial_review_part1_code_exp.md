# Adversarial Scientific Audit — Part 1: Code, Anti-Leakage, Experimental Fairness & Statistical Validity

**Reviewer Role:** Opposition Agent A21 (Team B — Destroyer #1: NeurIPS/ICML Area Chair & M.Tech External Examiner)  
**Target Codebase:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/`  
**Audit Date:** 2026-11-26  
**Methodology:** Direct line-by-line code inspection (`src/`, `experiments/scripts/`, `tests/`) plus independent forensic verification against raw datasets (`autobench_2026_answers.parquet`, SPROUT, RouterBench) and machine-readable confirmatory outputs (`results/metrics/*.csv`, `*.json`, `results/tables/*.md`). Every number below is directly observed and verified.

---

## Executive Verdict & Severity Triage

**Overall Recommendation (Current State): MAJOR REVISION REQUIRED BEFORE SUBMISSION / DEFENSE.**

The core engineering hygiene of BiCaR is genuinely clean: anti-leakage controls are structurally sound (`VC-1`), baseline pacers are bit-identical (`VC-2`), and the positive mechanism on SPROUT LODO (`RAGBench`, `MMLU-Pro`, `MuSR`), RouterBench `Chinese-Eval` / `MBPP mixed_uniform`, and SPROUT/RouterBench API price shocks is real (`VC-3`). **However, an adversarial NeurIPS/ICML Area Chair or rigorous M.Tech External Examiner will immediately identify 2 `CRITICAL` experimental/claim-boundary defects and 5 `MAJOR` methodological/reporting defects** that would sink the paper if left unaddressed or overstated in prose:

| ID | Severity | Audit Pillar | One-Line Defect Summary |
|---|---|---|---|
| **C-1** | `CRITICAL` | Experimental Fairness / Suite 3B | On `AutoBench-2026-10`, `Static-Lambda` (`0.9371` at `B/b = 0.33–0.63`) beats `BiCaR` (`0.9262`), `PD` (`0.9246`), and `TrueC-PD` (`0.9201`); `6/8` cells never shock `Static`'s model; non-contextual step-function argmax + a `$0.6584` (`301.4× b`) outlier causes bang-bang collapse and up to `26.9%` budget violations (`19.6%` for BiCaR). |
| **C-2** | `CRITICAL` | Regime Sensitivity / Suite 2 & Fig 2 | Pooled Suite 2 (RouterBench) fails Holm significance (`alpha=0.05`) across ALL 3 pacers (`p_holm = 0.0607, 0.9517, 0.1712`); on `MBPP`, BiCaR wins big on `mixed_uniform` (`+1.25 pp`, ID `+3.73 pp`) yet loses on bursts (`-1.00 / -1.14 pp`, and even `TrueC-PD` loses on all 6 burst cells!); Figure 2(a–b) plots an unrepresentative winning seed (`seed=0`, `+0.07 pp`) from a cell whose 10-seed mean is `-0.82 pp` (`8/10` losses). |
| **M-1** | `MAJOR` | Statistical Validity | Single-split pseudoreplication (`split_seed=101` shared across `90` streams/domain, `450`/suite), with-replacement pool reuse (`MBPP 1.41×`, `GPQA 1.26×`, `AutoBench 9.80×` from `n_te=102`), single-fold conditioning in Suites 3A/4B, and missing Holm correction on Table 3, Suite 4, and per-domain ID-Q tests. |
| **M-2** | `MAJOR` | Suite A Ablation Honesty | `BiCaR-UnboundedRLS` beats `BiCaR-Hier` on **4/6** Suite A scenarios (`MBPP`, `Chinese-Eval`, `MMLU-Pro`, `5x Shock`) despite `||w_sh|| = 1.5–9.0` and `lambda_max(P) = 42,700` on MBPP; `clip_corr` fires on only `0.1%` of steps (`0%` chosen), while update-frequency (`1` vs `resolve_every=5`) and lower ridge give RLS a short-horizon bias edge. Fig 6(a) omits `Chinese-Eval`/`GPQA` and plots 3/4 bars where RLS beats Hier. |
| **M-3** | `MAJOR` | Broken Diagnostic Upper Bound | `"OnlineLabel-PD (Label-UB)"` (`family="upper_bound"`) scores **LOWER than `PD-Base`** on BOTH Suite 1 (`0.7953` vs `0.7960`) and Suite 2 (`0.6618` vs `0.6681`; `-3.24 pp` on `Chinese-Eval`, `-1.77 pp` on `MMLU`) due to greedy selection bias with zero exploration. |
| **M-4** | `MAJOR` | Primary Variant & Control Nuances | `BiCaR-Shared+PD` outperforms primary `BiCaR-Hier+PD` overall on BOTH LODO suites (`0.7982` vs `0.7977` SPROUT; `0.6697` vs `0.6691` RouterBench); `Suite 4A WrapperHidden` shows a significant BiCaR regression (`-0.28 pp`, `p = 5.04e-07`, `83.3%` loss rate), contradicting Fig 5(b)'s `"Zero Waste"` title; `Suite B2` MBPP reverses at high `eta` (`-1.27 / -2.43 pp`). |
| **M-5** | `MAJOR` | Backbone Robustness (`MLP`) | `MLPRegressor(max_iter=40)` hits `ConvergenceWarning` on `c_model` in BOTH Suite B4 folds (`MBPP` and `RAGBench`, `n_iter_=40`); nonlinear backbones sharply shrink LODO cost-shift error on `MBPP` (`logC MAE: 0.77 -> 0.30 HGB -> 0.22 MLP`), shrinking BiCaR's delta (`+1.27 -> +0.34 -> +0.10 pp`) and slightly raising MLP MAE (`0.224 -> 0.226`). |
| **m-1** | `MINOR` | Documentation & Protocol Sync | A17's leakage notes `N-1`, `N-2`, `N-3` **were fixed** in code, making `data/metadata/leakage_audit.md` stale; `experimental_protocol.json:58` & script comments still cite `26,821` / `3.85x` vs observed `26,802` / `4.87–4.97x`; `generate_tables_figures.py:397-399` hardcodes `4.8726/4.9075/4.9423`. |
| **m-2** | `MINOR` | `Static-Lambda` Minor Asymmetries | `policies.py:375` disables the per-step affordability mask for `Static-Lambda` only (verified negligible accuracy effect `<= 0.0013`); `Suite 4A` calibrates `lam0 = 0.0` at `bf=0.30, 0.50` because 5-shot `b` exceeds all 0-shot costs. |
| **m-3** | `MINOR` | Tail Budget Ratios & LP Non-Binding | Individual SPROUT streams reach `B/b = 1.0632` (`BiCaR+PD`, `GPQA`) and `1.0782` (`BiCaR+PW`, `MATH`); `Offline-LP-Oracle` has `B/b = 0.822` on RouterBench (`0.641` on `MMLU`) because `bf=0.35` is non-binding for clairvoyant routing. |
| **m-4** | `MINOR` | Metric Conditioning & Timing Framing | `log_cost_mae_cal` is evaluated on-policy (chosen arm only); `efficiency_benchmark.json` benchmarks `Static` via `run_online_policy` (`0.0091 ms/q`) vs `PD-Base` via `run_bicar_policy(..., mode="none")` (`0.0522 ms/q`, `5.7×` loop bookkeeping overhead); `n_ensemble=2` vs `3` across scripts (verified bit-identical outputs). |
| **VC-1..4** | `VERIFIED CLEAN` | Core Hygiene & Real Positive Signal | Zero train/val/test/OOD leakage; strict post-decision label-free causality; bit-identical base pacers; real Holm-significant gains on SPROUT LODO, `Chinese-Eval`, `MBPP mixed_uniform`, and SPROUT/RouterBench API shocks; mathematically correct Wilcoxon/Holm implementations. |

---

## 1. Experimental Fairness, Bit-Identity & The AutoBench Pathology

### [CRITICAL] C-1: Suite 3B (`AutoBench-2026-10`) Is Structurally Broken as a Comparative Price-Shock Benchmark (`Static > BiCaR > PD > TrueC` + Up to `26.9%` Budget Violations)

**Inspected locations:** `experiments/scripts/run_main_experiments.py:317-372`, `results/metrics/main_summary.json:1424-1522`, `results/tables/table3_price_shocks.md:7`, `results/metrics/main_suite3_price_shocks.csv`, `data/raw/autobench_2026_answers.parquet`.

**Observed Anomaly:** In Table 3 (`AutoBench-2026-10`, 80 streams, 20 Oct-2026 LLMs):
- `Static-Lambda`: **`Q = 0.9371`** (`B/b = 0.5768`, `FB = 8.3%`)
- `BiCaR-Hier+PD`: `Q = 0.9262` (post `0.9264`, `B/b = 1.0117`, `FB = 2.1%`)
- `PD-Base`: `Q = 0.9246` (post `0.9253`, `B/b = 1.0098`, `FB = 1.5%`)
- `TrueC-PD (OracleCost-UB)`: **`Q = 0.9201`** (`B/b = 0.9912`, `FB = 0.1%`)

**Rigorous Root-Cause Proof (4 Compounding Pathologies):**

1. **Degenerate Non-Contextual Constant Predictors (`run_main_experiments.py:337-340`):** Because upstream AutoBench omits prompt text, `Qh_te = np.tile(pq_ab, (n_te, 1))` and `Ch_te = np.tile(pc_ab, (n_te, 1))` are **identical for every single prompt**. Consequently, for any fixed `lam`, `argmax_m [pq_ab[m] - lam * pc_ab[m]]` is a **discontinuous staircase function** over discrete Upper-Convex-Hull vertices with massive cost gaps:
   - `Gpt-oss-120b` (`cal_c = $0.000168`, `te_q = 0.8591`) -> `Gemma-4-31b-it` (`$0.000186`, `0.9036`) -> `Deepseek-v4-flash-0731` (`$0.000326`, `0.9225`) -> `Hy3` (`$0.000663`, `0.9404`) -> `Gpt-5.6-luna` (`$0.002939`, `0.9488`) -> `Qwen3.8-max` (`$0.010421`, `0.9514`) -> `Gpt-5.6-sol` (`$0.050574`, `0.9588`).
2. **6 of 8 AutoBench "Price Shock" Cells Never Shock `Static-Lambda`'s Model:**
   - At `bf = 0.04` (`b = $0.002184`), `calibrate_static_lambda` returns `lam0 = 7.9697`, which selects **`Hy3` on 100% of queries** (`te_c = $0.000727`, **`B/b = 0.3342`**, `Q = 0.9405`, `FB = 0.0%`). Because neither `Deepseek-v4-flash-0731` nor `Gpt-5.6-luna` is `Hy3`, **all 4 `bf = 0.04` cells (`3x/5x` on both models) have ZERO effect on `Static-Lambda`** (`Q = 0.9405`, `FB = 0.0%` identically!).
   - At `bf = 0.10` (`b = $0.005209`), `lam0 = 0.9572` selects **`Gpt-5.6-luna` on 100% of queries** (`te_c = $0.003246`, **`B/b = 0.6347`**, `Q = 0.9489`, `FB = 0.0%`). Thus both `Deepseek` `3x/5x` cells at `bf = 0.10` ALSO leave `Static-Lambda` untouched!
   - **Only 2 of 8 cells** (`Gpt-5.6-luna` `3x` and `5x` at `bf = 0.10`) actually shock `Static-Lambda`'s chosen model — and ONLY there does `Static-Lambda` degrade (`FB = 25.1% -> Q = 0.9260` at 3x; `FB = 41.6% -> Q = 0.9112` at 5x), where `BiCaR-Hier+PD` beats it (`0.9349` and `0.9343`).
3. **Catastrophic Theorem 2B Bang-Bang Oscillation in ALL Online Dual Pacers + Why `TrueC-PD` (`0.9201`) Loses to Both `Static` (`0.9371`) and `PD-Base` (`0.9246`):**
   - Because `Static-Lambda` sits motionless on `Hy3` (`0.334b`) or `Gpt-5.6-luna` (`0.635b`), it never oscillates.
   - By contrast, every online pacer (`PD-Base`, `EMA`, `Pathwise`, `BiCaR`, AND `TrueC-PD`) observes `c_t < b` (`0.334b - b < 0`), so it drives `lam` down until `lam -> 0`, discontinuously jumping onto **`Gpt-5.6-sol`** (`te_c = $0.0607 = 27.8× b`, with a single test query costing **`$0.6584 = 301.4× b = 30.14%` of the entire 1,000-query budget!**).
   - That single giant bill slams `lam` upward (`seed=0, Deepseek 3x, bf=0.04`: `PD lam_std = 183.7, lam_max = 814.5`; `BiCaR lam_std = 751.7, lam_max = 2750.9`; `TrueC lam_std = 228.4, lam_max = 1018.1`), knocking all dynamic pacers down to `Gemma-4-31b-it` (`0.9036`, `379–534/1000` calls) and `Deepseek` (`0.9225`, `227–475/1000` calls) instead of `Hy3` (`63–101` calls!). This Jensen collapse occurs **even pre-shock** (`bf=0.04`: `Static pre = 0.9383` vs `PD pre = 0.9170`, `BiCaR pre = 0.9185`, `TrueC pre = 0.9130`).
   - **Why `TrueC-PD` (`0.9201`) is even worse than `PD-Base` (`0.9246`) and `BiCaR` (`0.9262`):** AutoBench realized costs have massive prompt-to-prompt dispersion (`CV = std/mean` ranges `0.53–1.77`, median `0.94`) and **negative within-model cost–quality correlation** (`mean r = -0.141`, min `-0.465` across the 20 models — harder prompts generate longer, costlier, yet lower-scoring outputs). Because `Q_hat` is constant while `TrueC-PD` sees exact `C_true[t, m]`, `TrueC-PD` opportunistically selects `Gpt-5.6-sol` (`43` vs `24` calls for PD) and `Gpt-5.6-luna` (`198` vs `52` calls) whenever their realized cost on a prompt is transiently below average, consuming budget and elevating `lam_mean` (`215.0` vs `184.3`), which forces cheaper models (`Gemma-4-31b-it`, `379` calls) on harder high-cost prompts — strictly lowering expected accuracy when `Q_hat` lacks prompt-level signal!
4. **Severe Budget Violations (`19.6%–26.9%`):** Because `C_hat(Gpt-5.6-sol) = $0.0506` underestimates the `$0.6584` outlier by `13×`, the `c_eff <= max_aff * 1.15` guard fails to block it. Every single `>5%` violation in Suite 3 occurs on AutoBench `bf = 0.04`:
   - `Pathwise-Pacer`: max `B/b = 1.2692` (`+26.92%` violation; `3.9%` of Suite 3 `>1.05`)
   - `PD-Base`: max `B/b = 1.2267` (`+22.67%`; `4.6% >1.05`)
   - `BiCaR-Hier+Pathwise`: max `B/b = 1.2204` (`+22.04%`; `3.6% >1.05`)
   - `BiCaR-Hier+PD`: max `B/b = 1.1956` (`+19.56%`; `5.0% >1.05`)
   - (`TrueC-PD` stays `<= 1.0037` because it sees `$0.6584` ex-ante and blocks it via `afford`.)

**Remediation:**
- **Paper/Thesis (mandatory):** Do NOT present AutoBench-2026-10 as a clean win over `Static-Lambda` or cite `Static`'s `0.9371` without explaining it. Report AutoBench explicitly in two slices: (i) the **active-shock slice** (`Gpt-5.6-luna @ bf=0.10`, where `BiCaR 0.9346` beats `Static 0.9186` and `PD 0.9321`), and (ii) the **non-contextual bang-bang diagnostic** showing that constant-prediction frontiers without prompt features trigger Theorem 2B Jensen collapse and `19.6%–26.9%` outlier budget overruns in *all* deterministic dual pacers (even `TrueC-PD`).
- **Code (for revision):** Either shock the frontier model actually invoked at each budget (`Hy3` at `bf=0.04`, `Gpt-5.6-luna` at `bf=0.10`), or use a randomized/damped dual pacer (necessary for discrete non-contextual LPs where optimal policies are randomized mixtures of two adjacent hull vertices).

---

### [MINOR] m-2: `Static-Lambda` Per-Step Affordability Guard Asymmetry & Suite 4A `lam0 = 0.0`

**Inspected locations:** `src/routing/policies.py:341-345, 374-381`, `experiments/scripts/run_main_experiments.py:444-446`.

- `policies.py:375` writes `if enforce_hard_cap and policy_type not in ("static",):`, exempting `Static-Lambda` from the per-step `C_select[t] <= max_affordable * 1.15` mask while retaining the reserve-exhaustion fallback (`line 341`). Counterfactual verification on `RAGBench`, `MBPP`, and `GPQA` (`seed=0`) shows negligible accuracy impact (`RAGBench: 0.8599 vs 0.8599`; `MBPP: 0.4161 vs 0.4161`; `GPQA: 0.6385 vs 0.6372`), though it raises `Static-Lambda`'s fraction of streams with `B/b > 1.00` (`63.8%–77.2%`, max `1.0476`).
- In Suite 4A (`run_main_experiments.py:444-446`), `b` is set on the 5-shot scale (`~4.9×` higher than 0-shot), while `lam0` is calibrated on 0-shot `C_va`. For `bf in {0.30, 0.50}`, every 0-shot model's mean cost is `<= b`, so `calibrate_static_lambda` returns **`lam0 = 0.0`**, causing `Static-Lambda` to run pure `argmax Q_hat` until reserve exhaustion (`43%–69%` fallback). This legitimately models an uncalibrated 0-shot static router, but must be disclosed so reviewers do not suspect a bug.

**Remediation:** Remove `and policy_type not in ("static",)` in future code cleanup for strict code symmetry; explicitly note `lam0 = 0.0` at `bf = 0.30, 0.50` in Suite 4A prose.

---

### [VERIFIED CLEAN] VC-2: Apples-to-Apples Input & Dual-Pacer Bit-Identity

`PD-Base`, `EMA-Pacer`, `Pathwise-Pacer`, `BiCaR-Shared`, and `BiCaR-Hier` receive identical `StreamBatch`, `X_ctx`, `target_b`, `c0`, `prior_c`, `lam0`, `eta` (`0.02 / 0.05 / 0.02`), `ema_beta` (`0.10`), and hard-cap guards (`src/routing/bicar.py:168-193, 260-271` matches `src/routing/policies.py:341-381, 398-411`). Verified bit-identical by `tests/test_ospr_suite.py:108-127`, and our cross-script check confirmed `run_main_experiments.py` (`n_ensemble=2`) and `run_ablations_robustness.py` (`n_ensemble=3`) produce bit-identical `PD-Base` and `BiCaR-Hier` accuracy across all 5 shared domains (`|diff| <= 2.22e-16`).

---

## 2. Schedule & Regime Sensitivity (Suite 2 Non-Significance & The MBPP Burst Boundary)

### [CRITICAL] C-2: Pooled Suite 2 Fails Holm Significance (`p_holm = 0.0607`), MBPP Bursts Reverse Even `TrueC-PD` via Temporal Segregation + Quality-Bias Cancellation, and Figure 2(a–b) Plots an Unrepresentative Seed

**Inspected locations:** `results/metrics/statistical_tests.json:19-32, 75-130, 259-568`, `results/metrics/main_suite2_routerbench.csv`, `experiments/scripts/run_main_experiments.py:515-537`, `experiments/scripts/generate_tables_figures.py:424-445`, `results/metrics/sample_trajectories.json`.

**1. Exact Holm-Bonferroni Significance Reality Check (Primary Family, 18 Tests):**
- **Suite 2 (RouterBench-0shot, `n = 450` paired streams):**
  - `BiCaR-Hier+PD vs PD-Base` (`mean_quality`): `+0.001007` (`+0.10 pp`), `p_raw = 0.0158`, **`p_holm = 0.0607` (NOT `< 0.05`!)**.
  - `BiCaR-Hier+EMA vs EMA-Pacer`: `-0.000098` (`-0.01 pp`), `p_raw = 0.9517`, **`p_holm = 0.9517` (NULL!)**.
  - `BiCaR-Hier+Pathwise vs Pathwise-Pacer`: `+0.000565` (`+0.06 pp`), `p_raw = 0.0856`, **`p_holm = 0.1712` (NOT `< 0.05`!)**.
  - **Only** `IDQuality` (`+0.31 pp`, `p_holm = 0.0090`) and `vs Static-Lambda` (`+9.62 pp`, `p_holm = 3.00e-35`) are Holm-significant on Suite 2.
- **Suite 1 (SPROUT-o3mini, `n = 450`):** Overall quality IS Holm-significant across all 3 pacers (`PD: +0.17 pp, p_holm = 6.11e-06`; `EMA: +0.12 pp, p_holm = 0.0206`; `Pathwise: +0.14 pp, p_holm = 0.00018`), **BUT `S1_SPROUT_BiCaR_vs_PD_IDQuality` is NOT Holm-significant** (`+0.10 pp`, `p_raw = 0.0152`, **`p_holm = 0.0607`**)!
- **Per-Domain Holm Summary (10 LODO Domains, `n = 90` each):**
  - Holm-significant WINS (`4/10`): `RB: Chinese-Eval` (`+0.75 pp, p_holm = 1.78e-12`), `SP: RAGBench` (`+0.47 pp, p_holm = 2.13e-10`), `SP: MMLU-Pro` (`+0.45 pp, p_holm = 3.27e-05`), `SP: MuSR` (`+0.21 pp, p_holm = 0.0256`).
  - Non-significant (`5/10`): `RB: GSM8K` (`+0.15 pp, p_holm = 0.1689`), `RB: MMLU` (`+0.01 pp, p_holm = 0.8596`), `SP: MATH` (`-0.00 pp, p_holm = 0.7391`), `RB: Enterprise-NLP` (`-0.12 pp, p_holm = 0.1689`), `RB: MBPP` (`-0.29 pp, p_raw = 0.0277, p_holm = 0.1387`, `win_rate = 34.4%`, `loss_rate = 65.6%`).
  - Holm-significant LOSS (`1/10`): **`SP: GPQA` (`-0.27 pp, p_holm = 0.0046`, `loss_rate = 63.3%`)**.

**2. Complete Schedule × Budget Decomposition of `MBPP` (Explaining the `-0.29 pp` Average):**

| Schedule | `bf` | `PD-Base` Q | `BiCaR-Hier+PD` Q | `Delta Q` | `TrueC-PD` Q (`TrueC - PD`) | `Delta ID-Q` | `Delta OOD-Q` | `PD` Spend/b (ID / OOD) | `BiCaR` Spend/b (ID / OOD) |
|---|---|---|---|---|---|---|---|---|---|
| `mixed_uniform` | `0.10` | `0.6148` | `0.6159` | **`+0.11 pp`** | `0.6265` (`+1.17 pp`) | `+2.46 pp` | `-3.42 pp` | — | — |
| `mixed_uniform` | `0.20` | `0.6353` | `0.6479` | **`+1.27 pp`** | `0.6537` (`+1.84 pp`) | **`+3.38 pp`** | `-1.90 pp` | `0.328 / 2.013` | `0.809 / 1.286` |
| `mixed_uniform` | `0.35` | `0.6514` | `0.6753` | **`+2.39 pp`** | `0.6782` (`+2.68 pp`) | **`+5.34 pp`** | `-2.05 pp` | — | — |
| `ood_front_burst` | `0.10` | `0.6316` | `0.6103` | **`-2.13 pp`** | `0.6136` (**`-1.80 pp`**) | `+0.25 pp` | `-5.70 pp` | — | — |
| `ood_front_burst` | `0.20` | `0.6596` | `0.6551` | **`-0.45 pp`** | `0.6581` (**`-0.15 pp`**) | `+0.27 pp` | `-1.53 pp` | `0.985 / 1.021` | `0.994 / 1.004` |
| `ood_front_burst` | `0.35` | `0.6802` | `0.6761` | **`-0.41 pp`** | `0.6742` (**`-0.60 pp`**) | `-0.08 pp` | `-0.90 pp` | — | — |
| `ood_mid_burst` | `0.10` | `0.6330` | `0.6093` | **`-2.37 pp`** | `0.6145` (**`-1.85 pp`**) | `-0.22 pp` | `-5.58 pp` | — | — |
| `ood_mid_burst` | `0.20` | `0.6611` | `0.6530` | **`-0.82 pp`** | `0.6590` (**`-0.21 pp`**) | `-0.14 pp` | `-1.83 pp` | `0.986 / 1.019` | `0.996 / 1.002` |
| `ood_mid_burst` | `0.35` | `0.6786` | `0.6764` | **`-0.22 pp`** | `0.6747` (**`-0.39 pp`**) | `+0.21 pp` | `-0.87 pp` | — | — |

**Exact Two-Factor Mathematical Mechanism (A Fundamental Theoretical Boundary!):**
1. **Temporal Segregation Eliminates Theorem 2A ID Starvation for `PD-Base`:** Under `mixed_uniform` (`bf=0.20`), ID and OOD are interleaved every step, pinning `PD-Base` to ONE shadow price (`mean_lam_ID = 345.9 ≈ mean_lam_OOD = 345.6`), starving ID to `0.328b` spend (`ID = 0.6931`) while dumping `2.013b` on OOD. Under `ood_mid_burst` / `ood_front_burst` (600 contiguous MBPP queries `>>` dual relaxation time `O(1/eta)`), **`PD-Base` naturally tracks two distinct regime shadow prices (`mean_lam_ID = 107.4`, `mean_lam_OOD = 415.8`)**, allocating `0.986b` to ID and `1.019b` to OOD (`ID = 0.7460`, zero ID starvation!). The exact same burst-vs-mixed attenuation appears on `GSM8K` (`mixed: +0.66 pp` vs `front_burst: -0.11 pp`, `mid_burst: -0.09 pp`).
2. **Theory of Second Best (OOD Quality-Bias Cancellation):** Notice that **EVEN `TrueC-PD` (exact oracle costs!) LOSES to `PD-Base` on ALL 6 MBPP burst cells (`-0.15` to `-1.85 pp`)**! Forensic inspection of `Q_hat` vs `Q_true` and `rho_m` on `MBPP` explains why:
   - Weak models with **lower `rho_m`** have severely **overestimated `Q_hat`**: `mistral-7b-chat` (`Q_hat = 0.564` vs `Q_true = 0.344`, `+22 pp` upward bias, `rho = 5.35×`); `WizardLM-13B` (`0.515` vs `0.369`, `rho = 5.72×`); `mixtral-8x7b` (`0.641` vs `0.541`, `rho = 5.91×`).
   - Strong models have the **highest `rho_m`**: `gpt-4-1106-preview` (`Q_true = 0.687`, `rho = 12.76×`), `claude-v2` (`Q_true = 0.642`, `rho = 11.58×`), `claude-instant-v1` (`Q_true = 0.602`, `rho = 9.79×`).
   - Fixing `C_hat` WITHOUT fixing `Q_hat` strips away the accidental subsidy `PD-Base` gave to high-`rho`/high-quality models and routes MBPP prompts into low-`rho`/overestimated weak models (`Delta OOD-Q = -1.53` to `-5.70 pp`)! In `mixed_uniform`, massive ID recovery (`+3.73 pp`) overcomes this OOD loss; in long contiguous bursts, ID starvation vanishes (`Delta ID-Q ≈ 0`), leaving only the net Second-Best OOD loss.

**3. Unrepresentative Figure 2(a–b) Trajectory (`run_main_experiments.py:515-537`, `generate_tables_figures.py:424-445`):**
- Figure 2(a–b) plots `MBPP ood_mid_burst, b_frac=0.20, seed=0` with title `"MBPP Burst: Dual Shadow Price & ID Starvation Mitigation"`.
- Seed-by-seed inspection of `MBPP ood_mid_burst, bf=0.20` shows:
  - `seed=0` (plotted): `PD = 0.6586`, `BiCaR = 0.6593` (`dQ = +0.07 pp`, `dID = +1.01 pp`, `dOOD = -1.33 pp`).
  - `seeds 1..9`: **`8 of 10` seeds are NEGATIVE (`-0.80` to `-1.23 pp`)**; only `seed=0` (`+0.07 pp`) and `seed=5` (`+0.13 pp`) are positive!
  - **10-seed cell mean:** `dQ = -0.82 pp`, `dID = -0.14 pp`, `dOOD = -1.83 pp`!
- Presenting `seed=0` of a `-0.82 pp` losing cell as the canonical visual illustration of ID starvation mitigation is a severe representativeness defect that an Area Chair checking Table 2 (`MBPP: -0.0029`) against Figure 2 will immediately flag.

**Remediation:**
- **Paper/Thesis (mandatory):** (1) Explicitly report Suite 2's pooled non-significance (`p_holm = 0.0607` PD, `0.9517` EMA, `0.1712` PW) and SPROUT ID-Q (`p_holm = 0.0607`); (2) Formalize the **Schedule-Regime & Second-Best Quality-Bias Boundary** as an explicit theoretical/empirical scope condition (Theorem 2A requires temporally mixed arrival `burst_len << 1/eta`, and Theorem 1B requires OOD quality errors not negatively correlated with `rho_m`); (3) Replace Figure 2(a–b) with either `MBPP mixed_uniform` (`bf=0.20` or `0.35`, where ID starvation & recovery are strong and representative across all 10 seeds) or a domain with genuine mid-burst wins (`SPROUT MMLU-Pro` `+0.58 pp`, `SPROUT RAGBench` `+0.52 pp`, or `RouterBench Chinese-Eval` `+0.84 pp`).

---

## 3. Suite A `Unbounded-RLS` Honesty Check & Primary Variant Trade-Off

### [MAJOR] M-2: `BiCaR-UnboundedRLS` Outperforms `BiCaR-Hier` on 4/6 Suite A Scenarios; `clip_corr` Only Fires on `0.1%` of Steps; `bicar.py` Gives `Unbounded-RLS` a Step-Frequency & Low-Ridge Edge

**Inspected locations:** `src/routing/bicar.py:122-123, 178, 210-232`, `experiments/scripts/run_ablations_robustness.py:219, 279`, `results/metrics/ablations_robustness.json:4-429`, `experiments/scripts/generate_tables_figures.py:586-597` (Fig 6a).

**Observed Suite A Comparison (`ablations_robustness.json`, 10 seeds, `T = 1500`):**

| Scenario | `PD-Base` | `BiCaR-Hier` | `Unbounded-RLS` | `UnbRLS - Hier` | `Hier` `max ||w_sh||` | `UnbRLS` `max ||w_sh||` | `UnbRLS` `max_eig(P_sh)` (`seed=0`) |
|---|---|---|---|---|---|---|---|
| `RB: MBPP` | `0.6353` | `0.6479` | **`0.6508`** | **`+0.29 pp`** | `0.29` | **`5.60`** | **`42,700.4`** |
| `RB: Chinese-Eval` | `0.5948` | `0.6031` | **`0.6055`** | **`+0.23 pp`** | `0.32` | **`1.50`** | — |
| `SP: MMLU-Pro` | `0.8308` | `0.8340` | **`0.8343`** | **`+0.03 pp`** | `0.26` | **`4.41`** | — |
| `SP: 5x PriceShock` | `0.8191` | `0.8373` (post `0.8336`) | **`0.8380`** (post `0.8327`) | **`+0.08 pp`** (`-0.09` post) | `0.28` | **`3.75`** | — |
| `SP: RAGBench` | `0.8716` | **`0.8748`** | `0.8727` | `-0.20 pp` | `0.44` | **`8.99`** | `15.4` |
| `SP: GPQA` | `0.7164` | **`0.7117`** | `0.7091` | `-0.26 pp` (`MAE 0.451 vs 0.437`) | `0.29` | **`2.82`** | `14.2` |

**Exact Forensic Mechanism (Verified by Ablating `clip_corr`):**
1. **Not solely a `clip_corr` artifact:** Disabling `clip_corr` (`[-2.2, 2.5] -> [-50, +50]`) across 5 seeds changes `Unbounded-RLS` accuracy by at most `0.0007` (`RAGBench: 0.8713 -> 0.8714`, `GPQA: 0.7095 -> 0.7093`, `MBPP: 0.6482 -> 0.6489`, `Chinese-Eval: 0.6036 -> 0.6039`), and `clip_corr` triggers on only **`1/1500` (`0.1%`)** of candidate rows and **`0/1500` (`0.0%`)** of chosen models on `seed=0` (`max |raw_corr| = 2.32–2.67`).
2. **Why `UnbRLS` did not collapse at `T = 1500` despite `lambda_max(P_sh) = 42,700.4` and `||w_sh|| = 5.6–9.0`:**
   - The exploding eigenvectors of `P_sh` (`42,700.4` on `MBPP`) and `P_m` (`958.7` on `MBPP`) lie in **dormant/unexcited feature directions** (such as `non_ascii_ratio` on ASCII-only MBPP prompts, where `psi_j ≈ 0`), keeping `psi @ w_sh` temporarily insulated until a prompt excites that dormant direction — while `X_ctx in [-5, 5]`, `clip_y = 3.0`, and `clip_corr in [-2.2, 2.5]` act as hard outer guardrails preventing `exp()` overflow.
   - **Code asymmetry (`bicar.py:210-232`):** `Unbounded-RLS` updates `w_sh` at **every step** (`resolve_every = 1`) with decaying regularization (`reg_0 = 4.0 * 0.992^t -> 0`), whereas `BiCaR-Hier` resolves `w_sh` only every **`resolve_every = 5` steps** (`t >= 20`) with strong persistent ridge (`reg_sh = 30.0`, `reg_m = 15.0`). On short `T = 1500` streams with clean deterministic shifts (`MBPP`, `Chinese-Eval`), lower regularization + faster updates confer a slight bias advantage (`+0.23` to `+0.29 pp`), while on noisy high-variance domains (`RAGBench`, `GPQA`) the `10–20×` inflated weight norms degrade accuracy (`-0.20` to `-0.26 pp`) and worsen GPQA calibration (`logC MAE 0.451` vs `0.437`).
3. **Figure 6(a) Presentation Hazard (`generate_tables_figures.py:586-597`):** Figure 6(a) omits `Chinese-Eval` and `GPQA`, and on **3 of the 4 plotted bars** (`MBPP`, `MMLU-Pro`, `5x Shock`), `Unbounded-RLS` is visually *taller* than `BiCaR-Hier`!

**Remediation:**
- Add `max ||w_sh||` (and `max_eig(P_sh)` on MBPP) directly into Table 5, and write an explicit, honest explanation: at `T = 1500` with `clip_y=3.0` and `clip_corr in [-2.2, 2.5]`, `Unbounded-RLS` slightly beats `BiCaR-Hier` on 4/6 scenarios due to lower effective ridge and per-step updates, but exhibits `5–30×` weight-norm inflation (`1.5–9.0` vs `0.26–0.44`), covariance blow-up (`lambda_max(P) = 42,700` on MBPP), and variance degradation on noisy domains (`RAGBench -0.20 pp`, `GPQA -0.26 pp`). If running a supplementary long-horizon / dormant-feature stress test (e.g., `T = 5000` ASCII stream followed by sudden CJK burst), `UnbRLS` will expose its dormant-eigenvalue instability directly.

---

### [MAJOR] M-4: `BiCaR-Shared+PD` Beats Primary `BiCaR-Hier+PD` Overall on Both LODO Suites; `Suite 4A WrapperHidden` Regresses Significantly (`-0.28 pp`, `p = 5.04e-07`); `Suite B2` MBPP Reverses at High `eta`

**Inspected locations:** `results/metrics/main_summary.json:21-47, 727-753, 1532-1558, 1631-1657, 2029-2082`, `results/metrics/statistical_tests.json:741-754`, `results/metrics/ablations_robustness.json:561-590`, `experiments/scripts/generate_tables_figures.py:576`.

1. **`BiCaR-Shared+PD > BiCaR-Hier+PD` on Both Main LODO Suites:**
   - **Suite 1 (SPROUT, 450 streams):** `BiCaR-Shared+PD = 0.7982` (`ID = 0.8585`) vs `BiCaR-Hier+PD = 0.7977` (`ID = 0.8578`). `Shared` beats `Hier` on `3/5` domains (`GPQA: 0.7161 vs 0.7133`, avoiding `Hier`'s `-0.27 pp` GPQA loss!; `MATH: 0.8420 vs 0.8397`; `MuSR: 0.7297 vs 0.7288`).
   - **Suite 2 (RouterBench, 450 streams):** `BiCaR-Shared+PD = 0.6697` vs `BiCaR-Hier+PD = 0.6691`. `Shared` beats `Hier` on `4/5` domains (`MBPP +0.18 pp`, `Enterprise-NLP +0.25 pp`, `GSM8K +0.05 pp`, `MMLU +0.04 pp`), losing only on `Chinese-Eval` (`0.5941 vs 0.5961`).
   - **Where `BiCaR-Hier` is genuinely indispensable:** Suite 3 single-model API Price Shocks (`SPROUT: 0.8326` vs `Shared 0.8280`; `RouterBench: 0.7358` vs `Shared 0.7296 < PD 0.7304`) and multilingual tokenizer divergence (`Chinese-Eval`).
2. **Suite 4A `UniformShift_5shot_WrapperHidden` Significant Regression (Contradicts Fig 5(b) Title `"Zero Waste on Uniform/ID"`):**
   - Across all 60 streams (`3 budgets × 2 schedules × 10 seeds`), `BiCaR-Hier+PD` **loses to `PD-Base` on every single cell** (`mean_diff = -0.28 pp`, `95% CI [-0.36, -0.20] pp`, **`p = 5.04e-07`, `Cohen's d_z = -0.85`, `win_rate = 10.0%`, `loss_rate = 83.3%`**). `BiCaR-Shared+PD` also loses (`-0.21 pp`).
   - **Exact cause:** Under `WrapperHidden`, 0-shot (`1×`) and 5-shot (`4.95×`) prompts have **identical `X_ctx`**, making the `4.95×` shift an unobservable latent bimodal mixture (`log rho in {0, 1.60}`) orthogonal to `psi(x)`. On `bf=0.15, seed=0`, `BiCaR-Hier`'s per-model intercepts `w_m[:, 0]` absorb random finite-sample noise spanning `[-0.059, +0.461]` (`1.68×` spurious relative cost distortion across models!), slightly depressing `B/b` (`0.891` vs `0.901`) and accuracy (`-0.28 pp`). Conversely, under `PromptVisible`, `BiCaR-Hier+PD` is strictly neutral (`+0.03 pp`, `p = 0.6359`), and on `Pure_ID_Control` slightly positive (`+0.04 pp`, `p = 0.662` RouterBench; `+0.07 pp`, `p = 0.164` SPROUT).
3. **Suite B2 (`eta` Bang-Bang Curve) MBPP Reversal (`ablations_robustness.json:561-590`):** While `BiCaR-Hier` beats `PD-Base` across all `eta` on `RAGBench` (`+0.04` to `+0.98 pp`) and `MMLU-Pro` (`+0.12` to `+0.67 pp`), on `MBPP` it wins massively at `eta = 0.005` (`+3.32 pp`) and `0.02` (`+1.27 pp`) yet **loses sharply at `eta = 0.08` (`-1.27 pp`) and `eta = 0.25` (`-2.43 pp`)**.

**Remediation:** Explicitly frame `BiCaR-Shared` vs `BiCaR-Hier` as a **bias–variance universality trade-off** (paying `~0.05–0.06 pp` variance on pure LODO shifts to gain decisive `+0.46` to `+0.62 pp` protection on single-model API shocks and CJK tokenizer shifts); fix Figure 5(b)'s title and prose to report the `-0.28 pp` (`p = 5.04e-07`) hidden-wrapper latent-mixture variance penalty honestly; and note the `MBPP` high-`eta` reversal in Suite B2.

---

### [MAJOR] M-3: `"OnlineLabel-PD (Label-UB)"` Is Not a Valid Upper Bound (Scores Below `PD-Base` on Both Suites)

**Inspected locations:** `src/routing/policies.py:331-333, 358-362, 390-395`, `experiments/scripts/run_main_experiments.py:176-177`, `results/metrics/main_summary.json:75-88, 781-795`, `results/tables/table1_main_lodo.md:16`.

**Observed Numbers:**
- SPROUT-o3mini: `OnlineLabel-PD (Label-UB) = 0.7953` (`ID = 0.8442`) **< `PD-Base = 0.7960` (`ID = 0.8568`)** (`-0.07 pp` overall, `-1.26 pp` ID).
- RouterBench-0shot: `OnlineLabel-PD (Label-UB) = 0.6618` (`ID = 0.7273`) **< `PD-Base = 0.6681` (`ID = 0.7390`)** (`-0.62 pp` overall, `-1.17 pp` ID; collapses `-3.24 pp` on `Chinese-Eval` and `-1.77 pp` on `MMLU`).

**Root Cause:** `policies.py:358-362, 391-395` computes a naive unweighted running residual mean `bias_corr[grp, m_t]` strictly on the **self-selected queries where `m_t` won `argmax`**, with **zero exploration** and **zero cost calibration**. On `Chinese-Eval seed=0`, once `mixtral-8x7b` (`Q_true = 0.24, Q_hat = 0.63`) and `gpt-4` (`0.48` vs `0.74`) accumulate negative bias corrections, the greedy policy shifts mass to `gpt-3.5-turbo` (`424` vs `131` calls) and `claude-instant` (`Q_true = 0.06`), while selection bias on ID degrades `id_quality` on **all 10/10 domains** (`-0.9` to `-2.1 pp`). Labeling a degraded heuristic `"Label-UB"` (`family="upper_bound"`) is methodologically indefensible.

**Remediation:** Relabel it `"OnlineLabel-PD (Naive Greedy Label Baseline)"` (remove `"Label-UB"` and `upper_bound` framing everywhere in tables/text) and explain why naive online quality-bias correction fails under bandit selection bias without cost calibration or exploration.

---

## 4. Statistical Validity, Backbone Convergence & Budget Compliance

### [MAJOR] M-1: Single-Split Pseudoreplication, With-Replacement Pool Reuse & Incomplete Multiple-Testing Correction

**Inspected locations:** `experiments/scripts/run_main_experiments.py:47, 214, 327-330, 356, 403-407, 540, 543`, `experiments/scripts/run_ablations_robustness.py:70, 176`, `src/routing/policies.py:88-89`, `src/evaluation/metrics.py:10-76`, `experiments/scripts/generate_tables_figures.py:71-168`.

1. **Single-Split Pseudoreplication (`split_seed=101`):** Every stream in Suites 1, 2, and 5 (`90` paired streams/domain, `450`/suite) shares the **exact same single LODO train/val/test split** (`PromptFeaturizer`, `ExAnteRoutingPredictors`, `lam0`, `id_test`, and `ood_test` are fixed once per domain). Similarly, Suite 3A & Suite 4B condition on a single fold (`sp_folds["RAGBench"]` excluding RAGBench from ID; `rb_folds["MBPP"]` excluding MBPP from ID), and Suite 3B AutoBench splits `203` prompts once (`101` cal / `102` test). Treating `n = 450` (or `n = 90`, `n = 80`) resampled streams over one frozen model fit as independent draws in Wilcoxon signed-rank tests and 2,000-resample bootstrap CIs understates total uncertainty by ignoring predictor/split variance!
2. **With-Replacement Test-Pool Oversampling (`policies.py:88-89`):**
   - `AutoBench-2026-10`: `n_te = 102`, `T = 1000` -> **`9.80×` with-replacement repetition inside EVERY stream** across all 80 streams!
   - `RouterBench: MBPP`: `n_ood_test = 425 < 600` (`1.41×` -> `replace=True` inside every stream!).
   - `SPROUT: GPQA`: `n_ood_test = 476 < 600` (`1.26×` -> `replace=True` inside every stream!).
   - `SPROUT: MuSR` (`600/730 = 82%`) and `RB: Chinese-Eval` (`600/782 = 77%`) heavily overlap the same OOD prompts across all 10 seeds.
3. **Incomplete Holm-Bonferroni Scope (`generate_tables_figures.py:108, 136, 140-158`):**
   - Holm-Bonferroni IS applied to the `18` `primary_family` tests and `10` `per_domain_lodo` quality tests (`VC-4`: exact step-down implementation verified clean).
   - Holm-Bonferroni is **NOT applied** to `per_domain_lodo[*].id_quality` (10 tests), `per_dataset_price_shock` (6 tests; Table 3 reports raw `Wilcoxon p`, where AutoBench post-shock `p_raw = 0.0481` would fail Holm across 3 datasets!), or `controls_suite4` (8 tests).

**Remediation:**
- State explicitly in Methodology & Limitations that reported `p`-values and bootstrap CIs quantify **stream-arrival/budget/schedule variance conditional on fixed LODO split `split_seed=101`**, not cross-split generalization variance.
- Report domain-level summary statistics (`K = 10` domain means) alongside pooled stream tests, and apply Holm-Bonferroni to Table 3 (`per_dataset_price_shock`), Suite 4, and per-domain ID-Q tests.
- For camera-ready / journal extension, run `3–5` independent `split_seed` folds and use hierarchical/cluster bootstrap over `(split_seed, domain)`.

---

### [MAJOR] M-5: Suite B4 `MLPRegressor` Fails to Converge (`max_iter=40` `ConvergenceWarning`) & Nonlinear Backbones Reveal Linear-Misspecification Share on MBPP

**Inspected locations:** `src/models/predictors.py:54-63`, `experiments/scripts/run_ablations_robustness.py:390-417`, `results/metrics/ablations_robustness.json:990-1049`, `results/tables/table6_robustness_efficiency.md:5-10`.

- **Verified `ConvergenceWarning`:** Executing `ExAnteRoutingPredictors(backbone="mlp")` reproduces `ConvergenceWarning: Stochastic Optimizer: Maximum iterations (40) reached and the optimization hasn't converged yet.` on `c_model` in **both** Suite B4 folds (`MBPP: q_model n_iter_=22, c_model n_iter_=40`; `RAGBench: q_model n_iter_=25, c_model n_iter_=40`).
- **Substantive Backbone Caveat (`ablations_robustness.json:991-1048`):**
  - On `MBPP`, upgrading from `ridge_dense` to `hgb` or `mlp` slashes ex-ante `logC MAE` from **`0.773` -> `0.296` (HGB) -> `0.224` (MLP)**, and `HGB PD-Base` (`0.6676`) already outperforms `Ridge BiCaR` (`0.6479`) and `Ridge TrueC-PD` (`0.6537`)! Consequently, BiCaR's accuracy gain on `MBPP` drops from `+1.27 pp` (Ridge) -> `+0.34 pp` (HGB) -> `+0.10 pp` (MLP), and on `MBPP MLP` BiCaR slightly **worsens** `logC MAE` (`0.2244 -> 0.2257`).
  - On `RAGBench`, nonlinear backbones still exhibit large residual cost shift (`HGB MAE 0.472 -> 0.405`, `delta = +0.20 pp`; `MLP MAE 0.592 -> 0.480`, `delta = +0.08 pp`), confirming that OOD cost-shift blindness is NOT purely a Ridge artifact — though Ridge amplifies it on `MBPP`!

**Remediation:** Disclose the `MLP max_iter=40` `ConvergenceWarning` transparently (and bump to `max_iter=200` if rerunning Suite B4); explicitly acknowledge that stronger nonlinear ex-ante cost predictors shrink static OOD cost-shift headroom on `MBPP`, while remaining fundamentally powerless against unannounced mid-stream API price hikes (Suite 3) and unseen output-length shifts (`RAGBench`).

---

### [MINOR] m-3 & m-4: Budget-Ratio Tail Violations, `Offline-LP-Oracle` Non-Binding Budgets, On-Policy MAE Conditioning & Efficiency Timing Asymmetry

1. **Tail Budget-Ratio Compliance (`m-3`):** Mean `B/b` is tightly controlled on Suites 1–2 (`0.988–1.001`), but heavy-tailed realized bills can still breach `1.00` because `c_eff <= max_aff * 1.15` gates on *predicted* cost:
   - Suite 1 (SPROUT): `BiCaR-Hier+PD` has `20.2%` streams `>1.00`, `1.1% >1.02`, max **`1.0632`** (`GPQA bf=0.10 seed=8`); `BiCaR-Hier+Pathwise` has `35.6% >1.00`, `1.3% >1.02`, max **`1.0782`** (`MATH bf=0.10 seed=3`); `PD-Base` has `16.9% >1.00`, max `1.0301`.
   - Suite 2 (RouterBench): All methods stay `<= 1.0387` (`BiCaR-Hier+PD` max `1.0253`, `0.2% >1.02`).
   - Suite 3: SPROUT/RouterBench shocks stay well-behaved, whereas AutoBench `bf=0.04` breaches up to `19.6%–26.9%` (see C-1).
   - **Clarification on `Offline-LP-Oracle` (`B/b = 0.822` on RouterBench, `0.641` on `MMLU`):** At `bf = 0.35`, the clairvoyant LP achieves maximal accuracy below `target_b` (constraint non-binding, `lam* = 0`), so Table 1's `0.822` is mathematically expected and should be footnoted.
2. **On-Policy MAE Conditioning & Timing Framing (`m-4`):**
   - `log_cost_mae_cal` (`bicar.py:207-208`) is measured strictly on the **chosen model `m_t`** (`t >= T/5`), and Table 2 (`generate_tables_figures.py:125-126`) compares BiCaR's chosen-arm `log_cost_mae_cal` against `PD-Base`'s chosen-arm `log_cost_mae_raw` (different trajectories; note BiCaR's own same-trajectory `log_cost_mae_raw` is nearly identical: `0.499` vs `0.491` SPROUT, `0.368` vs `0.369` RouterBench). Label this explicitly as *post-warmup on-policy log-cost MAE*.
   - In `run_ablations_robustness.py:524-533` (`efficiency_benchmark.json`), `Static` calls `run_online_policy` (`0.0091 ms/q`), whereas `PD-Base` calls `run_bicar_policy(..., mode="none")` (`0.0522 ms/q`), adding ~`0.043 ms/q` of unused `Psi`/`Psi_m`/`w_sh_norm`/log-MAE bookkeeping. Report `BiCaR-Hier`'s absolute latency (`0.171 ms/q`, `5,848 q/s`) rather than framing `PD-Base` as inherently `0.052 ms/q`.
   - `n_ensemble=2` (`run_main_experiments.py:57`) vs `n_ensemble=3` (`run_ablations_robustness.py:83`) has zero effect on predictions (`|diff| <= 2.22e-16`), but should be unified for tidiness.

---

## 5. Anti-Leakage Audit Verification (Checking A17's `N-1`, `N-2`, `N-3` & Hunting for Remaining Bugs)

### [VERIFIED CLEAN] VC-1: Zero Material Leakage in Core Modules & Confirmed Remediation of `N-1`, `N-2`, `N-3`

Line-by-line inspection confirms ALL core anti-leakage invariants hold cleanly:
- **Prompt Deduplication & Zero Split Overlap:** `src/data/loaders.py:86-89, 140-143, 201-228` enforces `prompt_hash` deduplication and asserts zero hash intersection across `id_train`, `id_val`, `id_test`, `ood_test`.
- **Train-Only Featurizer & Ex-Ante Predictors:** `src/features/featurizer.py:58-122` and `src/models/predictors.py:84-133` fit TF-IDF, SVD, scalers, `q_model`, `c_model`, `cost_log_std`, and Duan smearing strictly on `id_train`; `predict_cost()` never takes realized costs.
- **Val-Only `lam0` & Strictly Causal Label-Free Online Loop:** `src/routing/policies.py:178-214` calibrates `lam0` strictly on `id_val`. `src/routing/bicar.py:160-271` uses `(w_sh, w_m, lam)` from steps `< t` to pick `m_t`, observes ONLY `C_true[t, m_t]` post-decision (never unselected counterfactual costs `m != m_t` and never `Q_true`), and records `Q_true[t, m_t]` solely for evaluation.
- **Status of A17's Three Audit Notes (`data/metadata/leakage_audit.md:80-84`):**
  - **`N-1` (`VERIFIED FIXED`):** `run_main_experiments.py:60-63` and `run_ablations_robustness.py:98-101` now compute `c0 = int(np.argmin(prior_c))` and `s0 = int(np.argmax(prior_q))` strictly on `id_train`.
  - **`N-2` (`VERIFIED FIXED`):** `run_main_experiments.py:317-343` removed the degenerate `ab_dec["subject"]` dummy completely and uses explicit prior-mean predictors + zero context.
  - **`N-3` (`VERIFIED FIXED`):** `run_main_experiments.py:436` now anchors Suite 4A `pc5` strictly on the 5-shot validation slice `idx5[va_p]` (NOT `te_p`). (Line `431` reads `C5_te` solely for a diagnostic `print` statement, never feeding any policy.)

### [MINOR] m-1: Stale Audit Metadata, Protocol Constants & Hardcoded Plot Values

- **`data/metadata/leakage_audit.md` is now out of date:** Lines `82–84` still describe `N-1`, `N-2`, and `N-3` as unpatched and cite pre-patch line numbers (`bicar.py:1-264` vs actual `1-298`; `featurizer.py:1-108` vs actual `1-122`). Update `leakage_audit.md` to reflect the verified fixes.
- **Stale Suite 4A metadata (`experimental_protocol.json:58`, `run_main_experiments.py:14, 415`):** Still cite `26,821 aligned queries` and `3.85x` uniform shift, whereas actual deduplicated aligned count is **`26,802`** and actual 0->5-shot cost ratio is **`4.872×–4.942×`** across all aligned queries (`4.901×–4.970×` on `te_p`).
- **Hardcoded Figure 1(b) Uniform-Shift Bar (`generate_tables_figures.py:397-399`):** Hardcodes `mins=[4.8726]`, `meds=[4.9075]`, `maxs=[4.9423]` instead of reading dynamically from data (`4.8724 / 4.9253 / 4.9420` all; `4.9005 / 4.9532 / 4.9700` test split). Notice `4.9075` is `(4.8726 + 4.9423) / 2` (midpoint), not the actual median (`4.9253`).

---

## Prioritized Remediation Checklist for Paper, Thesis & Code

1. **[MUST-FIX — Paper/Thesis Prose & Tables] Reframe Suite 3B AutoBench-2026-10 (`C-1`):** Separate the active-shock cells (`Gpt-5.6-luna @ bf=0.10`) from the 6 non-binding cells where `Static` sits on `Hy3` / unshocked `luna`; explicitly explain Theorem 2B bang-bang collapse under constant predictions + why `TrueC-PD` (`0.9201`) loses to `PD` (`0.9246`) and `Static` (`0.9371`); report the `19.6%–26.9%` tail budget violation from the `$0.6584` (`301× b`) outlier.
2. **[MUST-FIX — Paper/Thesis Claims & Fig 2] Report Suite 2 Non-Significance & MBPP Burst Boundary Honestly (`C-2`):** State clearly that pooled Suite 2 `p_holm = 0.0607` (PD), `0.9517` (EMA), `0.1712` (PW) and SPROUT ID-Q `p_holm = 0.0607` do NOT cross `0.05`; elevate the **Interleaved vs. Long-Burst Schedule Boundary + Second-Best Quality-Bias Cancellation** (proven by `TrueC-PD` losing on all 6 MBPP burst cells) as a core theoretical/empirical boundary; replace Figure 2(a–b) so it does not display a `seed=0` outlier from a `-0.82 pp` losing cell.
3. **[MUST-FIX — Paper/Thesis Tables & Prose] Transparent Reporting of `Unbounded-RLS` (`M-2`), `BiCaR-Shared` (`M-4`), `WrapperHidden` (`M-4`), `OnlineLabel-PD` (`M-3`), and `MLP` (`M-5`):**
   - Report all 6 Suite A scenarios with `max ||w_sh||` & `lambda_max(P)` (do NOT claim `UnbRLS` loses in accuracy at `T=1500`);
   - Explain `BiCaR-Shared > BiCaR-Hier` on LODO (`+0.05–0.06 pp`) vs `BiCaR-Hier >> BiCaR-Shared` on API price shocks & `Chinese-Eval`;
   - Fix Figure 5(b) `"Zero Waste"` wording to acknowledge the `-0.28 pp` (`p = 5.04e-07`) hidden-wrapper latent-mixture penalty;
   - Rename `"OnlineLabel-PD (Label-UB)"` to `"OnlineLabel-PD (Naive Greedy Label Baseline)"`;
   - Disclose `MLP max_iter=40` `ConvergenceWarning` and nonlinear-backbone shrinkage on `MBPP`.
4. **[MUST-FIX — Statistical Rigor (`M-1`)]** Explicitly disclose `split_seed=101` single-split pseudoreplication and `replace=True` pool oversampling (`MBPP 1.41×`, `GPQA 1.26×`, `AutoBench 9.80×`), add Holm-Bonferroni to Table 3 / Suite 4 / per-domain ID-Q, and report `K = 10` domain-level summaries.
5. **[CLEANUP — Docs & Code (`m-1`..`m-4`)]** Refresh `data/metadata/leakage_audit.md` (marking `N-1/N-2/N-3` closed), fix `26,821/3.85x` -> `26,802/4.87–4.97x` comments and hardcoded Fig 1(b) values, footnote `Offline-LP-Oracle` `B/b = 0.822` and on-policy MAE, and remove the `Static` affordability-mask exclusion & `MLP max_iter=40` cap in any code revision.
