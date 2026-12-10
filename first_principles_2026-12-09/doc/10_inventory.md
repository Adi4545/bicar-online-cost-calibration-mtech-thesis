# Part A — Inventory of every tunable constant and design choice

**How provenance was established.**
1. **Git history.** `git log -S<value>` on `src/`: every core constant enters in the initial snapshot `3b1961a` (2026-11-26), and none changes afterwards. Git therefore cannot say *why* a value was chosen.
2. **Docs:**
   - `experiments/configurations/frozen_config.yaml` (frozen values);
   - `state/decision_log.jsonl` and `rescue/c2_contamination_and_external_data_report.md` §1.3 (decision D06 at 15:15 on the pilot day; pilot scripts `experiments/scripts/pilot_bicar_dev.py` and `run_stage_f_pilot.py`);
   - `prereg_v2_amendment.yaml` (TOST margins);
   - `PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts/run_x4_v2_clean.py` (η grid);
   - thesis Ch. 3/6.

**Provenance codes.**
- **T-dev:** chosen after looking at development results on the *same* benchmarks (adaptive, not pre-registered).
- **T-val:** tuned on a validation split by a recorded rule.
- **Lit:** taken from the literature or a library default.
- **Arb:** no recorded justification.
- **Math:** fixed by a derivation.

## A1. Core router — `src/routing/bicar.py::run_bicar_policy`

| Constant | Value | file:line | Role | Provenance |
|---|---|---|---|---|
| η (PD, pathwise) | 0.02 | bicar.py:74; run_main_experiments.py:154,156,162 | dual step on relative overspend | **T-dev**: the Stage-F pilot used 0.25 (pathwise 0.15), saw λ overshoot (e.g. λ=1062 vs static 9.4 on MuSR), and cut to 0.02 "by 12.5×" (c2 report row d). No sweep below 0.02 was done before freezing. Suite B2 later tried {0.005, 0.02, 0.08, 0.25}. |
| η (EMA pacer) | 0.05 | run_main_experiments.py:155 | EMA pacer step | T-dev (same event); no recorded reason for 0.05 vs 0.02 |
| β (EMA filter, "α") | 0.10 | bicar.py:75 | EMA of the cost excess (memory 10) | Arb ("ParetoBandit-style"; no value cited) |
| γ_sh | 0.992 | bicar.py:77 | forgetting of the shared block (memory 125) | T-dev (D06); pilot RLS used 0.996 |
| γ_m | 0.985 | bicar.py:78 | forgetting of the per-model block (memory 66.7 visits) | T-dev (D06) |
| μ_sh (reg_sh) | 30.0 | bicar.py:79 | ridge anchor, shared | T-dev (D06); B3 grid 27/27 positive on MBPP/RAGBench afterwards |
| μ_m (reg_m) | 15.0 | bicar.py:80 | ridge anchor, per-model | T-dev (D06) |
| clip_y | 3.0 | bicar.py:81,206 | clip of one log-bill residual (×20) | T-dev (D06); pilot 4.0 |
| clip_corr | [−2.2, 2.5] | bicar.py:82-83,178 | applied log-multiplier bounds ([0.11, 12.2]×) | T-dev (D06); pilot ±3.5. 2.5≈ln 12.03 (largest per-model LODO shift, thesis Fig 1b); no recorded reason |
| resolve_every | 5 | bicar.py:85,231 | re-solve the shared system every k steps | Arb (compute) |
| warm-up resolve | t<20 | bicar.py:231 | re-solve every step early | Arb |
| pm_cols | (3,) = non-ASCII ratio | bicar.py:86,150-153 | per-model covariate | **T-dev**: added while looking at Chinese-Eval (c2 report row b) |
| λ_max | 100/b (u≤100) | bicar.py:126 | upper projection | Arb |
| λ init | clip(λ0) from validation bisection | bicar.py:127; policies.py:180-215 | starting price | Math (bisection to clear validation budget); 45 iterations, hi=50/b, ×4 growth, cap 1e9, returns 1e8 if infeasible: Arb |
| scale b | max(b, 1e-6) | bicar.py:125 | normalisation, u=λb | Math (dimensionless step) |
| normalisation s (omega85) | b − c0, with c0 = mean row-min ĉ | omega85_pacer_fix notebook (`run_minimal_router`) | alternative scale in the "pacer fix" | Arb (normalises by the *upgradeable* budget) |
| hard-cap reserve | 0.5·c_fb | bicar.py:168 | forced-cheapest trigger | Arb |
| affordability slack | 1.15 | bicar.py:190 | mask slack | Arb |
| c_fb | prior mean cost of the cheapest arm | bicar.py:130 | reserve unit | Arb (mean, not a quantile) |
| pathwise exponent | 1.5 | bicar.py:183 | remaining-budget pressure | Arb ("ADP-HT-style") |
| RLS P0 (ablation) | 0.25 shared, 0.40 per-model | bicar.py:122-123 | Unbounded-RLS control | from pilot (pilot_bicar_dev.py:62-63); Arb |
| log-MAE warm-up | T//5 | bicar.py:289-290 | metric warm-up | Arb |

## A2. Baselines — `src/routing/baselines.py`, `src/routing/policies.py`

| Constant | Value | file:line | Provenance |
|---|---|---|---|
| EWMA-PM γ_pm | 0.95 | baselines.py:71 | Arb (same values reused in router_repaired.PerModelEWMA) |
| EWMA-PM μ_pm | 2.0 | baselines.py:72 | Arb |
| receipt κ clip | [0.05, 20] | baselines.py:259 | Arb |
| build_stream defaults | T=1000, π=0.25 | policies.py:40-41 (the main runs override to 1500/0.40) | Arb |
| alternating bursts | 4 bursts | policies.py:71 | Arb |
| run_online_policy default η | 0.25 | policies.py | the Stage-F value; main runs pass 0.02 |
| LP oracle (1-D) | 120-point grid + Brent | policies.py:135-176 | replaced by the exact HiGHS LP in the review fix |

## A3. Features and predictors

| Constant | Value | file:line | Provenance |
|---|---|---|---|
| train/val split | 0.60/0.20, split_seed 101 | run_main_experiments.py:48 | Arb (frozen_config) |
| TF-IDF max_features | 10000 | run_main_experiments.py:51 | T-dev (pilot 8000 → D06) |
| n-grams | (1, 2) | same | Lit (standard) |
| sublinear_tf, min_df, max_df | True, 2, 0.98 | featurizer.py:49-51 | Lit/Arb |
| SVD dims | 48 | run_main_experiments.py:51 | T-dev (pilot 32 → D06) |
| ctx SVD dims | 8 (context = 10 surface + 8 = 18) | same | Arb |
| dense clip | ±5 (after standardisation) | featurizer.py:69 | Arb |
| sparse meta weight | 0.25 | featurizer.py:74 | Arb |
| Ridge α_q = α_c | 10 (library default 3) | run_main_experiments.py:57; predictors.py:22 | Arb |
| n_ensemble | 2 (default 5) | same | Arb (compute) |
| Duan smearing clip | [0.5, 3.0]; residual clip ±3 | predictors.py:102 | Lit (Duan 1983) + Arb clips |
| logĈ clip | [−18, 2] | predictors.py:127 | Arb (numerical) |
| HGB | lr 0.08, max_iter 80, depth 5 | predictors.py:68-70 | Arb. **This is the "0.08" in the question; it is not a pacer η.** |
| MLP | α=1e-2, max_iter 40 | predictors.py:58 | Arb |
| OOD thresholds | q90, q95 of the ID score | ood.py:27-28 | Lit/Arb |

## A4. Experiment design

| Constant | Value | Where | Provenance |
|---|---|---|---|
| T | 1500 | frozen_config.yaml; run_main_experiments.py:207 | Arb |
| π_OOD | 0.40 | frozen_config.yaml | Arb |
| budget fractions | {0.10, 0.20, 0.35}, with b = c̄_cheap + bf·(c̄_strong − c̄_cheap) | run_main_experiments.py:502 | Arb; controls 0.15/0.30/0.50; shocks 0.12/0.25; AutoBench 0.04/0.10 |
| stream seeds | 0–9 | frozen_config.yaml | Arb |
| shock time | t=500 (=T/3), ×3 and ×5 | run_main_experiments.py:257-295 | Arb |
| X4v2 seeds / T / bf | [404, 505, 606] / 290 / {0.1, 0.2, 0.35, 0.5, 0.7} | run_x4_v2_clean.py:47-49 | Arb (pre-registered) |
| X4v2 η | grid {0.001, …, 0.05}, tuned on id_val with mean BR ≤ 1.05 | run_x4_v2_clean.py:50,62-80 | **T-val** (recorded rule) |
| E04/E05 η | 0.005 | PROJECT_OMEGA_INFINITY E04/E05 scripts | Arb |
| TrainP99 guard | 99th percentile of the train ratio | run_e05_absorption_mechanism.py:99 | Arb |
| ex-ante cap level | q95 / q99 / max of the validation ratio, floored at 1 | src/routing/ex_ante_cap.py:49-56 | mine (review fix); swept here |
| omega85 minimal router | η=0.005, EWMA β 0.10, multiplier clip [0.1, 10], λ∈[0, 200], λ0=0 | omega85_pacer_fix notebook | Arb |
| omega85 ADP-HT | α=σ=0.08, η_t=0.5/√n, clip ±ln 10, median window 6, η_p 0.12 | same | Arb |
| "85th quantile" | **does not exist**; "omega85" = notebook version "Omega 8.5" | — | — |

## A5. Statistics

| Constant | Value | Where | Provenance |
|---|---|---|---|
| bootstrap draws | 2000 (seed 42 in metrics.py; 20261127 in stats_repaired) | metrics.py:13-15; stats_repaired.py:63,90 | Lit (convention) |
| α | 0.05 | metrics.py:14 | Lit |
| Holm families | P1, P1b, H2H, R1, R1b, M | rescue/analyze_rescue_results.py:238-266 | pre-specified in the rescue analysis |
| TOST margin | ±0.25 primary (≈⅓ of 0.88 pp); ±0.20/±0.30 sensitivity; ±0.30 post hoc (=0.29 pp MDE) | prereg_v2_amendment.yaml; stats_repaired.py:62 (default 0.30) | T-dev / value judgement |
| overlap rule | common interval [max min c, min max c] on monotone frontiers; 201 grid points; unsupported cells excluded | stats_repaired.py:17-56 | Math + Arb (201) |
| overrun threshold | BR > 1.05 | x4/x5 scripts | Arb |
