# Verified Review Claim Ledger (Section 6 Audit) — `omega_inf_v3`

**Auditor:** Subagent W1-1 — Review Claim Verifier & State Auditor (Mapped Division A/B/G Roles 02, 10, 35)  
**Workspace Root:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute`  
**Audit Method:** Direct Python/grep/source inspection of raw CSVs, JSONs, Parquets, and source modules (zero reliance on prior summary prose without raw verification).  
**BLock-Safety / Threading:** All Python verification runs executed with `VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.

---

## Executive Verdict Summary

| # | Review Claim | Verdict | Observed Core Metric(s) & Primary Scope | Key Caveat / Disclaimer |
|---|---|---|---|---|
| 1 | `BiCaR-Shared` ~`+2.24 pp` on `RB:MBPP` | **VERIFIED** *(scoped to `EV-5` `ridge_dense`)* | `+2.2392 pp` vs `EWMA-PM` (`+2.1579 pp` vs `PD-Base`) on `EV-5` `RB_202_MBPP_mixed` `ridge_dense` (`21` runs/method) | Collapses to `-0.0639 pp` on `hgb`; `EV-1B` single-budget `bf=0.20` (`n=4`) gives `+1.360 pp`; `PB-5` 6-budget Pareto gives `+2.9566 pp` |
| 2 | `TrainP99` max overrun `1.108x -> 1.039x` | **VERIFIED** *(scoped to `EV4B`; Prop. 5 holds on `EV4A`)* | `EV4B_Frontier_HeavyTails` (`n=120`): `1.1080x -> 1.0389x` (`0.00% > 1.05`); `EV4A_NonDev35` (`n=120`): `TrainP99` still hits `1.2883x` (`2.50% > 1.10`) | `EV4B` reduction is genuine (`EWMA-PM`: `F5` `ACI vs TrainP99` `p_holm_global=0.00123`; secondary `TrainP99 vs NoGuard` `p=1.144e-5`), but `TrainP99` fails to cap `AutoBench` (`EV4A_Sealed25` `1.1091x`, `EV4A_NonDev35` `1.2883x`) |
| 3 | `SignRun-EWMA` ~`+0.09 pp` | **VERIFIED** *(multiplicity & `EV-2` null caveats)* | `F3` (`n=72`): `+0.0943 pp` (`45/72`, `95% CI [+0.0277, +0.1645]`, `p=0.01745`, `p_holm_family=0.03491`, `p_holm_global=0.33161`) | Passes `F3` family Holm (`0.0349`) and unadjusted `EV-3` (`n=58`, `+0.0862 pp`, `p=0.03751`), **fails 24-test global Holm** (`0.3316`), NS on `EV-2` (`n=44`, `+0.0309 pp`, `p=0.6463`) and `EV-1B` (`n=14`, `+0.1277 pp`, `p=0.2334`) |
| 4 | Improvement on `7/8` Pareto curves | **VERIFIED** *(for `SignRun-EWMA` vs `EWMA-PM`)* | `EV-5` `mean_cost` Pareto (`8` curves): `SignRun-EWMA` vs `EWMA-PM` wins `7/8` (`mean +0.1005 pp`, sole loss `-0.0001 pp` tie on `Frontier_Combined hgb`) | Comparator-dependent: vs `PD-Base` wins only `3/8` (`+0.0004 pp`); vs `Receipt-IO` wins `4/6` (`+0.1213 pp`). `Agg-FS-PerModel` also wins `7/8` vs `EWMA-PM` (`+0.4400 pp`) |
| 5 | Close calls `~42–65%` of queries | **PARTIALLY VERIFIED** *(holds on Lagrangian score, FALSE on `Q_hat`)* | `root_cause_failure_analysis.md` Lagrangian score `norm_gap < 0.05`: `64.80%` (`SPROUT`), `41.73%` (`RB:MBPP`), `62.00%` (`AutoBench`) | Direct check on **`Q_hat` arrays** (`norm_gap < 0.05`) yields only **`34.60%`** (`SPROUT`), **`14.33%`** (`RB:MBPP`), and `60%–64%` (`AutoBench`)—claim conflates Lagrangian score gap with `Q_hat` gap |
| 6 | Close calls `~62–100%` of quality loss | **PARTIALLY VERIFIED** *(holds only vs `TrueC-PD` on Lagrangian score)* | `root_cause_failure_analysis.md` vs `TrueC-PD`: `62.3%` (`SPROUT`), `64.2%` (`MBPP`), `100.0%` (`AutoBench`, `n=50`) | On **`Q_hat` arrays**, loss share vs `TrueC-PD` is only **`32.48%`** (`SPROUT`) and **`28.87%`** (`MBPP`). Vs per-query oracle **`MaxQ`**, even Lagrangian score close calls give `1.0x` proportional share (`63.5%`, `41.8%`, `66.3%`). `AutoBench` `100%` is on tiny `n=50` with `0.000–0.002` denominator |
| 7 | `Agg-FS-PerModel` > `TrueC-PD` on `EV-5` Pareto | **VERIFIED** *(8-curve mean driven by `Frontier HLE`)* | `EV-5` vs `EWMA-PM`: `Agg-FS-PerModel +0.4400 pp` (`7/8`) > `TrueC-PD +0.4210 pp` (`5/8`); vs `PD-Base`: `+0.3372` > `+0.3111 pp`; vs `Receipt-IO`: `+0.2000` > `+0.1139 pp` | `Agg-FS-PerModel` trails `TrueC-PD` on `RB:MBPP ridge` and both `SPROUT` curves, but beats `TrueC-PD` on all 4 `Frontier HLE` curves + `RB:MBPP hgb` because `TrueC-PD` rejects `gpt-5`/`gemini-2.5-pro` on high-CoT `HLE` draws (`r <= 0` cost-quality) and `TrueC-PD` uses noisy `Q_hat` |
| 8 | Negative within-domain `out_tok` vs `score` correlations | **VERIFIED** *(with `HLE` & QA exceptions)* | Negative across WinoGrande (`11/11`, `mean_r=-0.2363`), SPROUT (`MATH 14/14 -0.3264`, `MMLU-Pro 14/14 -0.1614`, `RAGBench 13/14 -0.1342`), Frontier (`mmlupro 10/10 -0.2226`, `aime 10/10 -0.5732`, `arc-agi 9/10 -0.2596`), FusionBench (`mbpp 20/20 -0.2139`, `math 15/20 -0.1562`), AutoBench (`31/32 output_tokens -0.3478`, `30/30 reasoning_tokens -0.3320`) | Not universal in all domains: Frontier `hle` is `5/10` negative (`mean_r=+0.0185`); `SPROUT:MuSR` is `7/14` (`mean_r=-0.0126`); `FusionBench PartialTest` `trivia_qa`/`natural_qa` are `+0.0944`/`+0.0381` |
| 9 | Failure of heavier cost predictors (`EV-1A` & Stage 1) | **VERIFIED** | `EV-1A` (`n=24`): `Spline-Ridge` (`-18.73%` `LogMAE`) `-0.0268 pp` (`p=0.4274`); `HistGBR-Gamma` (`-22.07%` `LogMAE`) `-0.2569 pp` (`p=0.9664`); `GammaGLM-Dense` (`-10.03%` `LogMAE`) `+0.0585 pp` (`p=0.3902`) | `EV-1A` isolates cost-predictor changes with `Q_hat` fixed to `Ridge-Dense`; Stage 1 eliminated 14 predictors (`1,224` dev runs) for slow fits (`464–581s` sparse), small-`n` collapse (`MLP-Log` `AutoBench -0.808 pp`), or weaker/redundant routing |
| 10 | Failure of `ACI-Q90`, `Agg-FS-PerModel` (`PB-1..4`), and `BiCaR-Hier-Clip` | **VERIFIED** *(with `EV1B`/`PB2` nuances)* | `ACI-Q90` loses `F5` vs `TrainP99` (`2/36`, `p_holm_global=0.00123`, `=NoGuard` on `Sealed25`); `Agg-FS-PerModel` loses to `BiCaR-Shared` on non-dev `PB-1` (`-0.109 pp`, `p=0.0488`) & NS vs `EWMA-PM` on `PB-4` (`p=0.9674`); `BiCaR-Hier` = `90-100%` ties vs `Clip`, `Clip` loses `8/9` pooled shocks (`p=0.0117`) | Nuances: `BiCaR-Hier-Clip` matches `Agg-FS-PerModel` on `PB-2` (`0.8223`) and slightly edges `BiCaR-Shared` on `EV-1B` linear LODO (`0.73885` vs `0.73710`), while `Agg-FS-PerModel` passes `PB-4` vs `PD-Base` (`p_holm_global=0.0481`) and `EV-5` `RB:MBPP` (`+2.2586 pp`) |

---

## Detailed Claim-by-Claim Verification

### Claim 1: `BiCaR-Shared` achieves `~+2.24 pp` on `RB:MBPP`
- **Verdict:** **`VERIFIED` (exact in `EV-5` `RB_202_MBPP_mixed` with `ridge_dense` vs `EWMA-PM`)**
- **Exact Source Files & Scripts:**
  - [ev5_pareto_matched_spend.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/ev5_pareto_matched_spend.csv), [omega_v2_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/omega_v2_summary.json) (`pareto_deltas_pp`), [table_v2_5_pareto_deltas.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/tables/table_v2_5_pareto_deltas.md), [run_independent_eval_v2.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/experiments/run_independent_eval_v2.py#L939-L955)
  - Cross-checked against [ev1_nondev_offline_and_tier1.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/ev1_nondev_offline_and_tier1.csv), [pb1_lodo_controls_horizon.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/pb1_lodo_controls_horizon.csv), and [pb5_pareto.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/pb5_pareto.csv).
- **Experimental Config & Baselines:**
  - `EV-5`: `RouterBench-0shot` `MBPP` LODO (`split_seed=202`, `schedule="mixed_uniform"`, `pi_ood=0.40`, `T=1000`), `7` budgets `bf in {0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.60}`, `3` seeds (`21` runs per method), integrated over overlapping realized `mean_cost` via `matched_spend_pareto_delta` (`n_grid=50`).
  - `PB-5`: `RouterBench-0shot` `MBPP` LODO (`split_seed=202`, `ridge_dense`), `6` budgets `bf in {0.06, 0.10, 0.15, 0.20, 0.35, 0.50}`, `4` seeds (`24` runs per method).
  - `EV-1B`: `LODO:RouterBench:MBPP` (`split_seed in {202, 303}`, `bf=0.20`, `2` seeds, `n=4` runs per `(backbone, method)`).
- **Sample Sizes & Exact Point Estimates:**
  - `EV-5` `RB_202_MBPP_mixed` (`ridge_dense`, `21` runs/method, `7`-point Pareto curve):
    - `BiCaR-Shared` vs `EWMA-PM`: **`+2.2392 pp`** (`~+2.24 pp`)
    - `BiCaR-Shared` vs `PD-Base`: **`+2.1579 pp`**
    - Comparators vs `EWMA-PM`: `SignRun-EWMA = +0.0188 pp`, `Adaptive-EWMA-PM = +0.2005 pp`, `BiCaR-Hier-Clip = +2.0409 pp`, `Agg-FS-PerModel = +2.2586 pp`, `TrueC-PD = +2.7482 pp`.
  - `EV-5` `RB_202_MBPP_mixed` (`hgb`, `21` runs/method, `7`-point Pareto curve):
    - `BiCaR-Shared` vs `EWMA-PM`: **`-0.0639 pp`**, vs `PD-Base`: **`-0.0393 pp`** (vs `SignRun-EWMA +0.0770 pp`, `Agg-FS-PerModel +0.0753 pp`).
  - `EV-1B` `LODO:RouterBench:MBPP` (`bf=0.20`, `n=4` runs/backbone):
    - `ridge_dense`: `BiCaR-Shared = 0.65764` vs `EWMA-PM = 0.64404` (**`+1.360 pp`**), vs `PD-Base = 0.64172` (**`+1.592 pp`**), vs `SignRun-EWMA = 0.64226` (**`+1.538 pp`**).
    - `hgb`: `BiCaR-Shared = 0.65507` vs `EWMA-PM = 0.65170` (`+0.337 pp`), vs `PD-Base = 0.65142` (`+0.365 pp`).
  - `PB-5` `RB_MBPP_mixed` (`ridge_dense`, `24` runs/method, `6`-point Pareto curve):
    - `BiCaR-Shared` vs `EWMA-PM`: **`+2.9566 pp`**, vs `PD-Base`: **`+2.5082 pp`** (vs `Agg-FS-PerModel +2.7087 pp` vs `EWMA-PM`, `TrueC-PD +3.4955 pp`).
- **Disclaimers:**
  - The `+2.24 pp` number specifically refers to the **linear-backbone (`ridge_dense`) 7-budget matched-spend Pareto delta vs `EWMA-PM`** on `EV-5` `RB_202_MBPP_mixed`. It disappears completely under the nonlinear `hgb` backbone (`-0.0639 pp`), and is a single-regime (`split_seed=202`) Pareto curve rather than a multi-domain inferential test.

---

### Claim 2: `TrainP99` cuts maximum budget overrun from `1.108x -> 1.039x` (vs `EV4A` where `TrainP99` hits `1.2883x`)
- **Verdict:** **`VERIFIED` (exact on `EV4B_Frontier_HeavyTails`; Proposition 5 tail breach `1.2883x` verified on `EV4A_AutoBench_NonDev35`)**
- **Exact Source Files & Scripts:**
  - [ev4_sealed_heavy_tails.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/ev4_sealed_heavy_tails.csv), [omega_v2_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/omega_v2_summary.json) (`holm_families.F5_Risk_Guards_MaxBR`, `secondary_diagnostics`, `heavy_tail_summary`), [table_v2_4_heavy_tails_risk.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/tables/table_v2_4_heavy_tails_risk.md), [risk_control.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/src/risk_control.py#L97-L108), [run_independent_eval_v2.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/experiments/run_independent_eval_v2.py#L838-L912).
- **Experimental Config & Sample Sizes:**
  - `EV4B_Frontier_HeavyTails`: `LLMRouterBench-Frontier`, `n=120` streams per method (`2` split_seeds `{202, 303}` × `2` backbones × `2` scenarios `Natural_Tight`, `5x_Tight` × `3` tight budgets `bf in {0.05, 0.10, 0.15}` × `5` seeds, `T=800`).
  - `EV4A_AutoBench_Sealed25`: `AutoBench-2026-10` held-out final `25%` of `seed=101`, `n=60` streams per method (`2` backbones × `3` budgets `{0.06, 0.15, 0.30}` × `2` target models × `5` seeds, `T=400`).
  - `EV4A_AutoBench_NonDev35`: `AutoBench-2026-10` `{202, 303}` (`50/15/35`), `n=120` streams per method.
- **Exact Point Estimates, Breach Rates & p-values:**
  - **`EV4B_Frontier_HeavyTails` (`n=120`):**
    - `EWMA-PM+NoGuard`: `mean_q=0.7280`, `mean_br=0.9936`, `p99_br=1.0848`, **`max_br = 1.10795` (`1.1080x`)**, `>1.02 = 5.00%`, `>1.05 = 1.67%`, `>1.10 = 0.83%`, `fb_rate=1.18%`.
    - `EWMA-PM+TrainP99`: `mean_q=0.7288`, `mean_br=0.9852`, `p99_br=1.0150`, **`max_br = 1.03891` (`1.0389x`)**, `>1.02 = 0.83%`, **`>1.05 = 0.00%`**, **`>1.10 = 0.00%`**, `fb_rate=0.15%`.
    - (`FTTC-Receipt-PM`: `NoGuard max_br=1.0699` -> `TrainP99 max_br=1.0438`, `>1.05: 0.83% -> 0.00%`.)
  - **`EV4A_AutoBench_Sealed25` (`n=60`):**
    - `EWMA-PM+NoGuard`: `max_br = 1.2132x`, `p99_br = 1.1517x`, `>1.05 = 6.67%`, `>1.10 = 3.33%`.
    - `EWMA-PM+TrainP99`: `max_br = 1.1091x`, `p99_br = 1.0863x`, `>1.05 = 5.00%`, `>1.10 = 1.67%`, `mean_q = 0.9260` (vs `0.9258`).
  - **`EV4A_AutoBench_NonDev35` (`n=120`):**
    - `EWMA-PM+NoGuard`: `max_br = 1.2883x` (`1.288328`), `p99_br = 1.1392x`, `>1.05 = 5.83%`, `>1.10 = 2.50%`.
    - `EWMA-PM+TrainP99`: **`max_br = 1.2883x` (`1.288328`)**, `p99_br = 1.1392x`, `>1.05 = 3.33%`, `>1.10 = 2.50%`.
  - **Clustered `max_br` p-values (`EV-4` pooled):**
    - Pre-registered `F5` (`EWMA-PM+ACI-Q90` vs `EWMA-PM+TrainP99`, `n=36` clusters): `mean_diff = +0.01203` (`TrainP99` lower `max_br`: `0.9840` vs `0.9960`), `2/36` `ACI` wins, `wilcoxon_p = 5.341e-5`, **`p_holm_family = 2.136e-4`**, **`p_holm_global = 0.001228`**.
    - Secondary diagnostic (`EWMA-PM+TrainP99` vs `EWMA-PM+NoGuard`, `n=36` clusters): `mean_diff = -0.01560`, `18/36` strict wins (remaining `18` ties), `wilcoxon_p = 1.144e-5`, `sign_p = 7.629e-5`, `perm_p = 5.000e-5` (not part of the 24-test Holm family).
- **Disclaimers:**
  - The `1.108x -> 1.039x` reduction holds strictly on `EV4B_Frontier_HeavyTails` (`EWMA-PM`); it does **not** eliminate `>1.10x` tail breaches on small-sample `AutoBench-2026-10` (`1.1091x` on `Sealed25`, `1.2883x` on `NonDev35`), confirming Proposition 5 that no causal ex-ante affordability multiplier can guarantee a hard cap under extreme post-call reasoning spikes.

---

### Claim 3: `SignRun-EWMA` achieves `~+0.09 pp`
- **Verdict:** **`VERIFIED` (with multiplicity & non-dev null disclaimers)**
- **Exact Source Files & Scripts:**
  - [omega_v2_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/omega_v2_summary.json), [analyze_v2.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/experiments/analyze_v2.py#L108-L148), [ev1_nondev_offline_and_tier1.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/ev1_nondev_offline_and_tier1.csv), [ev2_nondev_token_tariff.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/ev2_nondev_token_tariff.csv), [ev3_sealed_prospective.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/ev3_sealed_prospective.csv).
- **Sample Sizes, Exact Point Estimates, CIs & p-values (Comparator: `EWMA-PM`, metric `post_quality` in pp):**
  - **Pre-registered Family `F3_Tier1_Opaque_Calibrators` (`EV-1B + EV-3`, `n=72` clusters):**
    - `SignRun-EWMA` (`63.2777%`) vs `EWMA-PM` (`63.1834%`): **`mean_diff = +0.0943 pp`** (`+0.094286 pp`), `median_diff = +0.0833 pp`, `95% CI [+0.0277, +0.1645] pp`, **`45/72` wins**, `wilcoxon_p = 0.01745`, `sign_p = 0.01034`, `perm_p = 0.00750`, **`p_holm_family = 0.03491`**, **`p_holm_global (24 tests) = 0.33161`**.
    - (`SignRun-EWMA` vs `PD-Base`, `n=72`: `+0.4625 pp`, `51/72` wins, `95% CI [+0.2679, +0.6709] pp`, `wilcoxon_p = 1.820e-5`, `p_holm_family = 7.279e-5`, `p_holm_global = 4.367e-4`.)
  - **Sealed `EV-3` (`n=58` clusters):**
    - `SignRun-EWMA` (`60.6878%`) vs `EWMA-PM` (`60.6016%`): **`+0.0862 pp`**, `median_diff = +0.0833 pp`, `95% CI [+0.0125, +0.1613] pp`, **`36/58` wins**, `wilcoxon_p = 0.03751`, `sign_p = 0.04405`, `perm_p = 0.02870` (unadjusted secondary).
  - **Non-Dev `EV-2` (`n=44` clusters):**
    - `SignRun-EWMA` (`62.8436%`) vs `EWMA-PM` (`62.8126%`): **`+0.0309 pp`**, `median_diff = -0.0342 pp`, `95% CI [-0.1746, +0.2499] pp`, **`20/44` wins**, `wilcoxon_p = 0.6463`, `sign_p = 0.7608`, `perm_p = 0.7845` (**NS**).
  - **Non-Dev `EV-1B` (`n=14` clusters):**
    - `SignRun-EWMA` (`74.0074%`) vs `EWMA-PM` (`73.8797%`): **`+0.1277 pp`**, `median_diff = +0.0831 pp`, `95% CI [-0.0271, +0.3032] pp`, **`9/14` wins**, `wilcoxon_p = 0.2334`, `sign_p = 0.1460`, `perm_p = 0.1748` (**NS**).
- **Disclaimers:**
  - Effect size vs `EWMA-PM` is small (`+0.0943 pp` on `F3`), **fails conservative 24-test experiment-wide Holm correction (`p_holm_global = 0.3316`)**, is non-significant on non-dev `EV-2` (`p=0.6463`) and `EV-1B` (`p=0.2334`) alone, and note that `ev3_sealed_prospective.csv` omitted the `ood_domain` column for `EV3A_Frontier_LODO`, pooling its 5 domains into 2 clusters (`n=58` rather than `n=66`). Zero spend confounding verified (`EV3` `spearman_rho = -0.00025, p = 0.9987`).

---

### Claim 4: Improvement on `7/8` Pareto curves
- **Verdict:** **`VERIFIED` (for `SignRun-EWMA` vs `EWMA-PM` on `EV-5`; comparator-dependent vs `PD-Base` and `Receipt-IO`)**
- **Exact Source Files & Scripts:**
  - [ev5_pareto_matched_spend.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/ev5_pareto_matched_spend.csv), [table_v2_5_pareto_deltas.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/tables/table_v2_5_pareto_deltas.md), [omega_v2_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/omega_v2_summary.json).
- **All 8 `(regime, backbone)` Curves (`SignRun-EWMA` `pareto_dq_pp`):**
  1. `Frontier_202_Combined_HLE+asym | hgb`: vs `EWMA-PM = -0.0001 pp` *(loss/virtual tie)*, vs `PD-Base = -0.7716 pp`, vs `Receipt-IO = -0.4261 pp`
  2. `Frontier_202_Combined_HLE+asym | ridge_dense`: vs `EWMA-PM = +0.1534 pp` *(win)*, vs `PD-Base = -0.2435 pp`, vs `Receipt-IO = +0.0566 pp`
  3. `Frontier_202_HLE_LODO | hgb`: vs `EWMA-PM = +0.2221 pp` *(win)*, vs `PD-Base = -0.6376 pp`, vs `Receipt-IO = -0.3951 pp`
  4. `Frontier_202_HLE_LODO | ridge_dense`: vs `EWMA-PM = +0.1030 pp` *(win)*, vs `PD-Base = -0.2085 pp`, vs `Receipt-IO = +0.0460 pp`
  5. `RB_202_MBPP_mixed | hgb`: vs `EWMA-PM = +0.0770 pp` *(win)*, vs `PD-Base = +0.1044 pp`
  6. `RB_202_MBPP_mixed | ridge_dense`: vs `EWMA-PM = +0.0188 pp` *(win)*, vs `PD-Base = -0.0521 pp`
  7. `SPROUT_202_Combined_LODO+asym | hgb`: vs `EWMA-PM = +0.1884 pp` *(win)*, vs `PD-Base = +1.3574 pp`, vs `Receipt-IO = +0.7861 pp`
  8. `SPROUT_202_Combined_LODO+asym | ridge_dense`: vs `EWMA-PM = +0.0414 pp` *(win)*, vs `PD-Base = +0.4546 pp`, vs `Receipt-IO = +0.6605 pp`
- **Aggregates Across Curves:**
  - `SignRun-EWMA` vs `EWMA-PM`: **`7/8` wins, `0` ties, `1` loss** (`-0.00010 pp`), mean delta **`+0.1005 pp`**.
  - `SignRun-EWMA` vs `PD-Base`: **`3/8` wins, `5` losses**, mean delta **`+0.0004 pp`** (dragged down by `Frontier HLE` anomaly).
  - `SignRun-EWMA` vs `Receipt-IO` (`6` curves with token counts): **`4/6` wins, `2` losses**, mean delta **`+0.1213 pp`**.
  - Other comparators vs `EWMA-PM`: `Agg-FS-PerModel` (`7/8` wins, mean `+0.4400 pp`), `BiCaR-Shared` (`6/8` wins, mean `+0.3883 pp`), `FTTC-Receipt-Shared` (`6/6` wins, mean `+0.2445 pp`), `FTTC-Receipt-PM` (`0/6` wins, mean `-0.2073 pp`).
- **Disclaimers:**
  - Each curve integrates the interpolated quality difference across 7 budgets (`3` seeds/budget = `21` runs per method per curve) over the overlapping realized `mean_cost` interval (`n_grid=50`); no formal p-value exists across `n=8` curves (where 4 are correlated `Frontier HLE` variants).

---

### Claim 5: Close calls account for `~42–65%` of queries
- **Verdict:** **`PARTIALLY VERIFIED` — Metric Definition Critical (holds for Lagrangian score gap, FALSE for raw `Q_hat` gap)**
- **Exact Source Files & Direct Verification:**
  - [root_cause_failure_analysis.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/reports/root_cause_failure_analysis.md#L53-L68) (`§2.3`, dev `split 101` only).
  - Direct independent Python audit on dev split `101` (`SPROUT:RAGBench` `T=1500`, `RouterBench:MBPP` `T=1500`, `AutoBench-Dev25` `T=50`).
- **Exact Numbers Observed:**
  - **`root_cause_failure_analysis.md` §2.3 (Normalized top-2 Lagrangian score gap `s = Q_hat - lambda_t * C_hat`, `< 0.05`):**
    - `SPROUT-o3mini (RAGBench)`: **`64.80%`** (`972/1500`); raw score gap `< 0.05`: `79.13%` (`1187/1500`).
    - `RouterBench-0shot (MBPP)`: **`41.73%`** (`626/1500`); raw score gap `< 0.05`: `62.00%` (`930/1500`).
    - `AutoBench-2026-10 (dv50)`: **`62.00%`** (`31/50`); raw score gap `< 0.05`: `100.00%` (`50/50`).
  - **Direct verification on `prepare_fold_multi_backbone(seed=101)` (`omega_absolute` standard split `101`) comparing Lagrangian score vs `Q_hat` arrays directly:**
    - `SPROUT:RAGBench` (`T=1500`): Lagrangian score `norm_gap < 0.05` = **`61.40%`** (`921/1500`), whereas **`Q_hat` `norm_gap < 0.05` = `34.60%` (`519/1500`)** (`Q_hat` raw gap `< 0.05` = `56.27%`).
    - `RouterBench:MBPP` (`T=1500`): Lagrangian score `norm_gap < 0.05` = **`38.87%`** (`583/1500`), whereas **`Q_hat` `norm_gap < 0.05` = `14.33%` (`215/1500`)** (`Q_hat` raw gap `< 0.05` = `29.47%`).
    - `AutoBench-Dev25` (`T=50`, `mf=5000, svd=32`): Lagrangian score `norm_gap < 0.05` = **`62.00%`** (`31/50`, exact match), whereas `Q_hat` `norm_gap < 0.05` = `60.00%` (`30/50`). (`mf=10000, svd=48`: score `70.00%`, `Q_hat` `64.00%`.)
- **Disclaimers:**
  - The `42–65%` figure **must** be explicitly stated as the **normalized top-2 Lagrangian score gap** `(s_(1) - s_(2)) / (s_(1) - s_(M)) < 0.05` under `PD-Base` (`bf=0.20, eta=0.02`), NOT the top-2 `Q_hat` gap (which is `14.3%–34.6%` on `RouterBench`/`SPROUT`). It is also strictly dev-split-`101` (`n=1` split per dataset) and `lambda_t`-dependent.

---

### Claim 6: Close calls cause `~62–100%` of quality loss
- **Verdict:** **`PARTIALLY VERIFIED` — Holds ONLY vs `TrueC-PD` under Lagrangian score gap (NOT vs `MaxQ` oracle, NOT on `Q_hat` arrays, and fragile on `n=50` AutoBench)**
- **Exact Source Files & Direct Verification:**
  - [root_cause_failure_analysis.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/reports/root_cause_failure_analysis.md#L53-L68) (`§2.3`), verified directly via Python on dev split `101`.
- **Exact Numbers Observed:**
  - **`root_cause_failure_analysis.md` §2.3 (Lagrangian score `norm_gap < 0.05`, `PD-Base` vs `TrueC-PD`):**
    - `SPROUT:RAGBench`: `PD=0.8769` vs `TrueC=0.8867` (`-0.98 pp`), boundary loss share vs `TrueC-PD` = **`62.3%`**; vs per-query oracle `MaxQ` = **`63.5%`**.
    - `RouterBench:MBPP`: `PD=0.6396` vs `TrueC=0.6694` (`-2.98 pp`), boundary loss share vs `TrueC-PD` = **`64.2%`**; vs `MaxQ` = **`41.8%`**.
    - `AutoBench-Dev25` (`T=50`): `PD=0.9472` vs `TrueC=0.9492` (`-0.20 pp`), boundary loss share vs `TrueC-PD` = **`100.0%`**; vs `MaxQ` = **`66.3%`**.
  - **Direct verification on `prepare_fold_multi_backbone(seed=101)`:**
    - `SPROUT:RAGBench` (`PD=0.8665`, `TrueC=0.8821`, `MaxQ=0.9902`):
      - Lagrangian score `norm_gap < 0.05` (`61.40%` queries): loss vs `TrueC-PD` = **`70.51%`**, loss vs `MaxQ` = **`55.19%`**.
      - **`Q_hat` `norm_gap < 0.05` (`34.60%` queries):** loss vs `TrueC-PD` = **`32.48%`**, loss vs `MaxQ` = **`34.09%`**.
    - `RouterBench:MBPP` (`PD=0.6344`, `TrueC=0.6506`, `MaxQ=0.8940`):
      - Lagrangian score `norm_gap < 0.05` (`38.87%` queries): loss vs `TrueC-PD` = **`100.00%`**, loss vs `MaxQ` = **`34.93%`**.
      - **`Q_hat` `norm_gap < 0.05` (`14.33%` queries):** loss vs `TrueC-PD` = **`28.87%`**, loss vs `MaxQ` = **`11.30%`**.
    - `AutoBench-Dev25` (`T=50`, `mf=5000, svd=32`, `PD=0.9393`, `TrueC=0.9393`, `MaxQ=0.9833`):
      - Lagrangian score `norm_gap < 0.05` (`62.00%` queries): loss vs `TrueC-PD` = **`100.00%`** (tiny `TrueC - PD` diff), loss vs `MaxQ` = **`52.58%`**.
      - `Q_hat` `norm_gap < 0.05` (`60.00%` queries): `TrueC - PD` denominator flips sign (`-1533.96%` ratio); loss vs `MaxQ` = **`52.23%`**.
- **Mathematical Disclaimers:**
  1. Relative to per-query oracle `MaxQ`, Lagrangian score close calls (`41.7%–64.8%` of queries) account for almost the **exact proportional share** (`41.8%–66.3%` in `root_cause_failure_analysis.md`; `34.9%–55.2%` in our check)—i.e., **~0.9–1.0x**, NOT excess concentration!
  2. Concentration (`1.54x–1.61x` in `MBPP`/`AutoBench`) exists specifically relative to `TrueC-PD` because `TrueC-PD` uses the exact same `Q_hat` and `lambda_t` rule and differs only by $\lambda_t (C_{t,m} - \hat{C}_{t,m})$, which by algebra can only flip `argmax` when the top-2 Lagrangian score gap is small relative to $\lambda_t |C - \hat{C}|$.
  3. On `AutoBench-Dev25` (`n=50`), `PD-Base` vs `TrueC-PD` differs by `<= 0.002` (`0.20 pp`), making `100.0%` loss share sensitive to single-query perturbation.

---

### Claim 7: `Agg-FS-PerModel` exceeds `TrueC-PD` under matched-spend Pareto (`EV-5`), and mathematical explanation of the `Frontier HLE` anomaly
- **Verdict:** **`VERIFIED` (on 8-curve mean across `EV-5`; driven by `Frontier HLE` anomaly + `RB:MBPP hgb`)**
- **Exact Source Files & Scripts:**
  - [ev5_pareto_matched_spend.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/ev5_pareto_matched_spend.csv), [table_v2_5_pareto_deltas.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/tables/table_v2_5_pareto_deltas.md), [omega_v2_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/omega_v2_summary.json), [llmrouterbench_frontier_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/data/llmrouterbench_frontier_compact.parquet).
- **Exact Curve-by-Curve Comparison (`EV-5` `pareto_dq_pp` vs `EWMA-PM`):**

| `(regime, backbone)` | `Agg-FS-PerModel` | `TrueC-PD` | `Agg-FS-PerModel - TrueC-PD` | `BiCaR-Shared` | `SignRun-EWMA` |
|---|---:|---:|---:|---:|---:|
| `Frontier_202_Combined_HLE+asym \| hgb` | `+0.2218` | `+0.0992` | **`+0.1226`** | `+0.7066` | `-0.0001` |
| `Frontier_202_Combined_HLE+asym \| ridge_dense` | `+0.1957` | `-0.3394` | **`+0.5352`** | `+0.3274` | `+0.1534` |
| `Frontier_202_HLE_LODO \| hgb` | `+0.4009` | `+0.3093` | **`+0.0915`** | `+0.7947` | `+0.2221` |
| `Frontier_202_HLE_LODO \| ridge_dense` | `+0.0832` | `-0.4274` | **`+0.5106`** | `+0.2740` | `+0.1030` |
| `RB_202_MBPP_mixed \| hgb` | `+0.0753` | `-0.0800` | **`+0.1554`** | `-0.0639` | `+0.0770` |
| `RB_202_MBPP_mixed \| ridge_dense` | `+2.2586` | `+2.7482` | `-0.4896` | `+2.2392` | `+0.0188` |
| `SPROUT_202_Combined_LODO+asym \| hgb` | `-0.0444` | `+0.1233` | `-0.1677` | `-1.2544` | `+0.1884` |
| `SPROUT_202_Combined_LODO+asym \| ridge_dense` | `+0.3290` | `+0.9348` | `-0.6058` | `+0.0828` | `+0.0414` |
| **8-Curve Mean vs `EWMA-PM`** | **`+0.4400`** (`7/8`) | **`+0.4210`** (`5/8`) | **`+0.0190 pp`** | `+0.3883` (`6/8`) | `+0.1005` (`7/8`) |
| **8-Curve Mean vs `PD-Base`** | **`+0.3372`** (`4/8`) | **`+0.3111`** (`3/8`) | **`+0.0261 pp`** | `+0.2827` (`2/8`) | `+0.0004` (`3/8`) |
| **6-Curve Mean vs `Receipt-IO`** | **`+0.2000`** (`4/6`) | **`+0.1139`** (`2/6`) | **`+0.0861 pp`** | `+0.1506` (`5/6`) | `+0.1213` (`4/6`) |

- **Mathematical Explanation of Why `Agg-FS-PerModel` Beat `TrueC-PD` (`Frontier HLE` Anomaly):**
  1. **`TrueC-PD` Is NOT a Universal Oracle When $\hat{Q}$ Is Miscalibrated & Cost Correlates Negatively/Zero With Quality:** `TrueC-PD` solves $\arg\max_m (\hat{Q}_{t,m} - \lambda_t C_{t,m})$ using **noisy ex-ante $\hat{Q}_{t,m}$** and online mirror-descent $\lambda_t$ ($\eta = 0.02$). Knowing exact realized post-call cost $C_{t,m}$ only guarantees Pareto dominance if $\hat{Q}_{t,m} = \mathbb{E}[Q_{t,m} \mid x_t]$ (true conditional expected quality) and $\lambda_t = \lambda^*$.
  2. **Empirical Cause on `Frontier HLE` (`n=488`):** On `HLE`, `gpt-5` (`26.43%` acc, `$0.07774`/q) and `gemini-2.5-pro` (`23.57%` acc, `$0.13304`/q) outperform cheap models (`3.07%–6.97%` acc) by `~4x–8x`, while within-model output token length has **zero or negative correlation with correctness** (`claude-sonnet-4 r=-0.0564`, `glm-4.6 r=-0.0522 / rho=-0.1015`, `deepseek-v3-0324 r=-0.0392`). When `TrueC-PD` observes a long-CoT realized bill $C_{t,m}$ *before* routing, $\lambda_t C_{t,m}$ spikes and causes `TrueC-PD` to **reject `gpt-5` / `gemini-2.5-pro` on high-CoT queries**—spending slightly less at every `bf` (e.g., `HLE_LODO ridge_dense bf=0.60`: `TrueC-PD c=$0.01228, q=0.4983` vs `PD-Base c=$0.01256, q=0.5040`; `bf=0.10`: `TrueC-PD c=$0.00296, q=0.4620` vs `PD-Base c=$0.00304, q=0.4810`) and losing `-0.5711` to `-0.7531 pp` vs `PD-Base`.
  3. **Why `Agg-FS-PerModel` Benefits:** Smooth ex-ante cost calibrators avoid `TrueC-PD`'s per-query CoT spike rejection, and `Agg-FS-PerModel` blends `BiCaR-Shared` (which achieves `+0.2740` to `+0.7947 pp` over `EWMA-PM` on the 4 `Frontier` curves and `+2.2392 pp` on `RB_202_MBPP_mixed ridge_dense`) with `EWMA-PM`, giving it `+0.2218` to `+0.4009 pp` on `Frontier` `hgb` and `+2.2586 pp` on `RB:MBPP` `ridge_dense`—enough to edge `TrueC-PD` by `+0.0190 pp` on the 8-curve average even though `TrueC-PD` still beats `Agg-FS-PerModel` on `RB:MBPP ridge_dense` (`+0.4896 pp`) and both `SPROUT` curves (`+0.1677` and `+0.6058 pp`).

---

### Claim 8: Negative within-domain `out_tok` vs `score` correlations across Frontier, WinoGrande, SPROUT (plus FusionBench & AutoBench)
- **Verdict:** **`VERIFIED` (predominantly negative across reasoning/math/code domains; near-zero/mixed on `HLE` and short-answer QA)**
- **Exact Source Files:**
  - [llmrouterbench_frontier_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/data/llmrouterbench_frontier_compact.parquet), [llmrouterbench_winogrande_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/data/llmrouterbench_winogrande_compact.parquet), [sprout_o3mini_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/data/raw/sprout_o3mini_compact.parquet), [fusionbench_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/data/raw/fusionbench_compact.parquet), [fusionbench_partial_test_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/data/fusionbench_partial_test_compact.parquet), [fusionbench_think_test_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/data/fusionbench_think_test_compact.parquet), [autobench_2026_matrix.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/data/raw/autobench_2026_matrix.parquet).
- **Direct Measurements (`out_tok` vs `score` Pearson `r` across models within domain):**
  - **Frontier (`M=10`):** `mmlupro` (`n=2,911`): `10/10` negative (`mean_r=-0.2226`, `glm-4.6 r=-0.4391, p=1.77e-137`); `aime` (`n=55`): `10/10` negative (`mean_r=-0.5732`, `glm-4.6 r=-0.8677, p=1.02e-17`); `arc-agi` (`n=349`): `9/10` negative (`mean_r=-0.2596`, `gemini-2.5-pro r=-0.6626, p=1.76e-45`); `simpleqa` (`n=500`): `6/10` negative (`mean_r=-0.0728`); `hle` (`n=488`): **`5/10` negative (`mean_r=+0.0185`)**.
  - **WinoGrande (`n=1,267, M=11`):** **`11/11` negative**, `mean_r=-0.2363` (`Intern-S1-mini r=-0.7071, p=1.39e-192`; `DeepSeek-R1-Distill-Qwen-7B r=-0.3894`).
  - **SPROUT (`M=14`):** `MATH` (`n=9,651`): `14/14` negative (`mean_r=-0.3264`); `MMLU-Pro` (`n=11,745`): `14/14` (`mean_r=-0.1614`); `GPQA` (`n=476`): `14/14` (`mean_r=-0.0834`); `RAGBench` (`n=1,827`): `13/14` (`mean_r=-0.1342`); `OpenHermes` (`n=18,859`): `12/14` (`mean_r=-0.1012`); `MuSR` (`n=730`): `7/14` (`mean_r=-0.0126`).
  - **FusionBench (`M=20`):**
    - Train: `mbpp` (`n=335`) `20/20` negative (`mean_r=-0.2139`, `deepseek-r1 r=-0.7181`), `gsm8k` (`n=500`) `18/20` (`-0.1723`), `math` (`n=504`) `15/20` (`-0.1562`, `deepseek-r1 r=-0.7555`), `gpqa` (`n=400`) `15/19` (`-0.0920`), `natural_qa` (`n=427`) `14/20` (`-0.0212`).
    - `PartialTest`: `mbpp` (`n=41`) `18/20` (`-0.2573`), `math` (`n=56`) `17/20` (`-0.1717`), `gsm8k` (`n=50`) `15/20` (`-0.1161`), `natural_qa` (`n=50`) `9/20` (`+0.0381`), `trivia_qa` (`n=50`) `4/19` (`+0.0944`).
    - `ThinkTest`: `math` (`n=10`) `18/20` (`-0.3233`), `gsm8k` (`n=13`) `14/19` (`-0.1314`), `natural_qa` (`n=50`) `13/20` (`-0.0311`), `trivia_qa` (`n=50`) `7/19` (`+0.0413`).
  - **AutoBench (`autobench_2026_matrix.parquet`):** Pooled `output_tokens` vs `score` (`n=5,321`): `r=-0.2241 (p=1.54e-61)`, `rho=-0.2726`, **`31/32` models negative (`mean_r=-0.3478`)**; pooled `reasoning_tokens` vs `score` (`n=5,297`): `r=-0.2037 (p=1.04e-50)`, **`30/30` models negative (`mean_r=-0.3320`)**.
- **Disclaimers:**
  - Mechanism reflects "ramblings / failed reasoning loops" on wrong answers (especially in math/code/CoT models like `deepseek-r1` and `Intern-S1-mini`), but is **not** uniform on knowledge-lookup QA (`trivia_qa`, `natural_qa`, `hle`) where longer answers can correlate neutrally or slightly positively with correctness.

---

### Claim 9: Failure of heavier cost predictors (`EV-1A` `Spline-Ridge`, `GammaGLM`, `HistGBR-Gamma` & Stage 1 eliminations) to improve routing despite `-19%` to `-22%` `Log-MAE`
- **Verdict:** **`VERIFIED`**
- **Exact Source Files & Scripts:**
  - [ev1_nondev_offline_and_tier1.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/ev1_nondev_offline_and_tier1.csv), [table_v2_1_offline_predictors.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/tables/table_v2_1_offline_predictors.md), [omega_v2_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/omega_v2_summary.json) (`F4_Offline_Predictors`), [dev_stage1_offline_predictors.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/dev_stage1_offline_predictors.csv), [candidate_search_history.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/config/candidate_search_history.json).
- **Exact Point Estimates & Family `F4` Holm Tests (`EV-1A`, `Q_hat` fixed to `Ridge-Dense`, `n=24` clusters, `96` runs/predictor):**
  - `Ridge-Dense` (ref): `LogMAE = 0.4927`, `mean_q = 0.7690`, `dq = 0.0000 pp`, `max_br = 1.0191`.
  - `Spline-Ridge`: `LogMAE = 0.4004` (**`-18.73%`**), `mean_q = 0.7687`, `dq = -0.0268 pp` (`7/24` wins, `95% CI [-0.2234, +0.1863]`, `wilcoxon_p = 0.4274`, `p_holm_family = 1.0`).
  - `GammaGLM-Dense`: `LogMAE = 0.4433` (`-10.03%`), `mean_q = 0.7696`, `dq = +0.0585 pp` (`14/24` wins, `95% CI [-0.1509, +0.2497]`, `wilcoxon_p = 0.3902`, `p_holm_family = 1.0`).
  - `HistGBR-Gamma`: `LogMAE = 0.3840` (**`-22.07%`**), `mean_q = 0.7664`, `dq = -0.2569 pp` (`11/24` wins, `95% CI [-0.8334, +0.2103]`, `wilcoxon_p = 0.9664`, `p_holm_family = 1.0`).
  - `HistGBR-LogSq`: `LogMAE = 0.3753` (`-23.82%`), `mean_q = 0.7663`, `dq = -0.2723 pp` (vs `HistGBR-Gamma`: `+0.0154 pp`, `6/24` wins, `wilcoxon_p = 0.1895`, `p_holm_family = 0.7582`).
  - `Factorized-Token-Ridge` (`SPROUT` only, `n=48` runs): `LogMAE = 0.6060` (`+23.00%` worse), `dq = -0.2078 pp`.
- **Stage 1 Dev Eliminations (`1,224` runs, `14` eliminated + `Ridge-Sparse` unpromoted):**
  - `HistGBR-LogMAE` achieved `-30.5%` dev `LogMAE` (`0.3294` vs `0.4737`), yet gained only `+0.1236 pp` vs `HistGBR-LogSq` (`+0.2756 pp`); `MLP-Log` collapsed on `AutoBench-Dev25` (`-0.8083 pp`, `LogMAE 2.5962`); `ElasticNet-Sparse` (`464.2s`, `-0.1366 pp`) and `Lasso-Sparse` (`581.3s`, `-0.1502 pp`) failed on speed and accuracy; `TweedieGLM-Dense` (`-0.1553 pp`), `Quantile-Dense-50/80` (`-0.0886/-0.1770 pp`), `Huber-Dense` (`-0.0974 pp`), `Lasso-Dense` (`-0.0214 pp`), `ElasticNet-Dense` (`-0.0035 pp`), `ExtraTrees-Log`/`RandomForest-Log` (dominated by `HistGBR`), `HistGBR-LogQ80` (`AutoBench -0.053 pp`), and `Factorized-Token-HGB` (`-0.0404 pp`, `19.5s` fit) were eliminated.
- **Disclaimers:**
  - `EV-1A` specifically isolates *cost-predictor* capacity with `Q_hat` held fixed (`ridge_dense`). When `Q_hat` and `C_hat` are *both* upgraded to `hgb`, baseline quality shifts depending on domain (`+1.1 pp` on `RB:MBPP`, `-0.6 pp` on `AutoBench` / `SPROUT` LODO).

---

### Claim 10: Failure of previous online conformal (`ACI-Q90`) and aggregation (`Agg-FS-PerModel` on `PB-1..PB-4` / `BiCaR-Hier-Clip` unclipped vs clipped) methods
- **Verdict:** **`VERIFIED` (with honest `EV-1B`/`PB-2` nuances on `BiCaR-Hier-Clip` & `PB-4`/`EV-5` nuances on `Agg-FS-PerModel`)**
- **Exact Source Files & Direct Verification:**
  - `ACI-Q90`: [ev4_sealed_heavy_tails.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/ev4_sealed_heavy_tails.csv), [risk_control.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/src/risk_control.py#L51-L94), [omega_v2_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/omega_v2_summary.json).
  - `Agg-FS-PerModel`: [path_b_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/path_b_summary.json), [pb1_lodo_controls_horizon.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/pb1_lodo_controls_horizon.csv), [pb4_fresh_external.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/pb4_fresh_external.csv), [pb5_latency_clean.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/pb5_latency_clean.json), [hostile_peer_review.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/hostile_peer_review.md).
  - `BiCaR-Hier` vs `BiCaR-Hier-Clip`: [src/routing/bicar.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/bicar.py#L145-L257), [src/routing/baselines.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/baselines.py#L140-L310), [table11_master_holm_multilevel.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue_v3/table11_master_holm_multilevel.md), [previous_method_registry.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/config/previous_method_registry.json).
- **Exact Quantitative Verification:**
  1. **`ACI-Q90` (`EV-4`):**
     - `F5`: `EWMA-PM+ACI-Q90` (`max_br = 0.9960`) vs `EWMA-PM+TrainP99` (`0.9840`): `+0.01203` worse, only `2/36` wins, `wilcoxon_p = 5.341e-5`, **`p_holm_family = 2.136e-4`**, **`p_holm_global = 0.001228`**.
     - `EWMA-PM+ACI-Q90` vs `NoGuard` (`n=36`): `-0.00357`, `6/36` wins, `p_holm_family = 0.1172`, `p_holm_global = 0.6641` (NS).
     - Bit-identical to `NoGuard` on `EV4A_AutoBench_Sealed25` (`1.2132x`, `mean_q=0.9258`) and same `max_br = 1.1080x` on `EV4B_Frontier_HeavyTails` because `q_init=0.0` shrinks by `0.008` per non-exceedance step.
  2. **`Agg-FS-PerModel` (`PB-1`–`PB-4`):**
     - `PB-1` non-dev `{202, 303}` `ridge_dense` `mixed_uniform` (`n=10`): **`72.7889%` vs `BiCaR-Shared` `72.8984%` (`-0.1094 pp`, `3/10` wins, `wilcoxon_p = 0.04883`)**; vs `PD-Base` fails Holm (`7/10`, `p = 0.08398`, `p_holm_family = 0.4199`, `p_holm_global = 1.0`).
     - `PB-2` non-dev (`n=10`): vs `PD-Base` fails Holm (`p_holm_family = 0.1367`, `p_holm_global = 0.5195`); vs `EWMA-PM` NS (`p = 0.9219`); hits `max_br = 1.0999x`.
     - `PB-3` (`AutoBench`, `n=72`): hits `max_br = 1.3729x` (`NoGuard`) and `1.2879x` (`p99Guard`), below `PD-Base` quality (`0.9365` vs `0.9383` Ridge; `0.9294` vs `0.9315` HGB).
     - `PB-4` Fresh (`n=46` cells): passes vs `PD-Base` (`36/46`, `p_holm_global = 0.0481`), **fails completely vs `EWMA-PM` (`19/46` wins, `wilcoxon_p = 0.9674`, `p_holm_family = 1.0`, `p_holm_global = 1.0`)**.
     - CPU step latency: `0.66435 ms/q` (`9.33x` slower than `EWMA-PM` `0.07117 ms/q` in Path B; `0.2376 ms/q` vs `0.0848 ms/q` in `EV-5`).
  3. **`BiCaR-Hier` (unclipped) vs `BiCaR-Hier-Clip`:**
     - **Unclipped vs Clipped parity:** Across `3,255` paired runs in Rescue v3, `BiCaR-Hier` and `BiCaR-Hier-Clip` produce `90%–100%` exact `0.00000 pp` ties (`S1 Ridge`: `0.73033` vs `0.73039`, `mean abs diff < 0.003 pp` on Suites `1, 2, 3, 4B`), while unclipped `BiCaR-Hier` lacks the cross-residual clipping (`baselines.py:280,288`) needed for Proposition 4's uniform norm bound.
     - **Structural defects & empirical failures:** Both share collinear `[1, bicar_ctx]` / `[1, non_ascii]` intercepts (`75/173` = `0.4335` steady-state leakage), `3.40x` slower forgetting (`gamma_m=0.985` vs `0.95`), and wall-clock vs event-time decay asymmetry. `BiCaR-Hier-Clip` loses to `EWMA-PM` on `8/9` pooled shock models (`-0.123 pp`, `p=0.0117`) and `5/5` `S2B` models (`-0.193 pp`), and trails `SignRun-EWMA` on `EV-5` `SPROUT` (`-0.4687` vs `+0.1884 pp` `hgb`) and `Frontier` `hgb`.
- **Disclaimers:**
  - `BiCaR-Hier-Clip` is not universally worse on LODO: on `EV-1B` linear LODO (`ridge_dense`, `n=8` runs) it averages `0.73885` vs `BiCaR-Shared` `0.73710`, and on `PB-2` it ties `Agg-FS-PerModel` (`0.8223`). Its failure is specifically its inability to beat simpler `EWMA-PM` on price shocks and simpler `BiCaR-Shared` on `S1`/`EV-5` linear LODO.
