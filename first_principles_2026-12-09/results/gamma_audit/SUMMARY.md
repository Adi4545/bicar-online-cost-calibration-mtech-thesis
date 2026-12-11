# Forgetting-factor (γ) audit for BiCaR — 2026-12-10

Scripts: `scripts/exp_gamma_audit.py` (selftest / run), `scripts/exp_gamma_audit_analyze.py`, `scripts/gamma_audit_valctx.py`.
Raw data: `raw/*.csv` (32,040 runs), `all_runs.csv`, `table_all.csv`, `matched_spend_deltas.csv`, `selection_criterion.csv`,
`paired_tests_test.csv`, `gamma_mu_grid.csv`, `spotcheck_existing_sweeps.csv`, full tables in `tables.md`, figure `gamma_audit_tied.png`.
`src/` was **not modified** (BiCaR/EWMA source is exec'd with additive logging patches; selftest asserts bit-identical decisions).

**Environment note:** run with `/workspace/repos/bicar-venv-pinned` (sklearn 1.3.0). The newer `bicar-venv` (sklearn 1.9.1)
does **not** reproduce the cached fold features (max |Δ| = 9.07 on RAGBench); the pinned venv reproduces them to ≤2.3e-12.

## 1. Provenance of 0.992 / 0.985
| Where | What it says |
|---|---|
| `src/routing/bicar.py:77-78`, `src/routing/baselines.py:87-88` | defaults `gamma_sh=0.992`, `gamma_m=0.985` |
| `experiments/configurations/frozen_config.yaml:27-28`, `state/experimental_protocol.json:32-33`, `rescue/prospective_protocol.json:21-22` | frozen copies |
| `experiments/scripts/pilot_bicar_dev.py:61` | predecessor used naive RLS with a single `forgetting=0.996` |
| `state/decision_log.jsonl:6` (D06, 2026-11-26 15:15 IST) | replaced RLS by bounded-Gram ridge; rationale is only about RLS covariance blow-up — **no γ value is justified** |
| `rescue/c2_contamination_and_external_data_report.md:87` | D06 "set … `gamma_sh=0.992`, `gamma_m=0.985` …" as dev-pool tuning; no sweep artifact |
| `viva/viva_question_bank.md:198` (Q050), `:542` | post-hoc rationale: N_eff = 1/(1−γ) = 125 queries (shared) vs ≈67 visits of an arm (per-model) |
| git | values present since the first commit `3b1961a` (2026-11-26 21:32 IST); no earlier history |

Verdict: **heuristic, hand-set during development (D06) on the same dev pools.** No derivation, no pre-freeze validation sweep, and no
literature value (Russac 2019 discounted ridge etc. justify the *mechanism*, not these numbers). The "125 vs 67" story is a description, not a derivation.
Note the per-model Gram is decayed only when that arm is chosen, so γ_m = 0.985 is a memory of ≈67 *visits*, not 67 queries.

## 2. Existing sweeps verified
`results/sweeps/sweep_gamma_{sh,m}.csv` re-run on 18 rows (RAGBench/MBPP/MMLU, bf=0.20, seed 1, γ∈{0.9, 0.985/0.992, 1.0}):
**18/18 quality bit-exact**, budget ratio max |Δ| = 2.2e-16 (CSV float round-trip). The existing summary already showed a flat curve:
γ_sh 0.90→1.0 spans 73.24–73.42 (0.18 pp) with γ_sh = 1.0 the highest; γ_m spans 73.40–73.47 with γ_m = 0.90 the highest.

## 3. Design
10 LODO folds (5 SPROUT + 5 RouterBench), bf ∈ {0.10, 0.20, 0.35}, T = 1500, η = 0.02, hard cap on, same streams/seeds/RNG for every config.
* **VAL** (selection only): streams from each fold's `id_val` pool, seeds 100–102 (ID-only; the OOD domain cannot be used without peeking).
* **TEST** (report only): repo streams (id_test + held-out OOD domain, mixed_uniform, π_ood = 0.4, seeds 0–2).
* Regimes: **stationary**; **step** (t ≥ 750: 4× on the 2 most cost-efficient arms, 0.25× on the 2 most expensive remaining arms, chosen from training statistics);
  **drift** (linear 1→3× on top-half-efficiency arms, 1→0.5× on the rest); **spikes** (2 % of queries, all bills ×10).
* Matched-spend = mean quality gap vs PD-Base on the common realised-spend interval of the 3-budget curves (same method as `exp_H_analysis`).
* Selection criterion: mean matched-spend gain over the 4 VAL regimes. Paired tests: 10 domain-cluster bootstrap on TEST.

## 4. Results — TEST, tied γ (γ_sh = γ_m), μ_sh = 30, μ_m = 15
msd = matched-spend quality vs PD-Base (pp); MAE = |log c_eff − log c_t| after warm-up; over>1.05 = % streams with spend > 1.05·B.

| method | stat q | stat msd | stat MAE | step msd | step MAE | post-shock MAE 50 / 150 | drift msd | drift MAE (2nd half) | spike msd | spike MAE (non-spike) | spike over>1.05 / max BR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PD-Base | 72.99 | 0 | 0.442 | 0 | 0.738 | 0.874 / 0.898 | 0 | 0.949 | 0 | 0.444 | 3.3 % / 1.39 |
| EWMA-PM | 73.05 | +0.07 | 0.364 | +0.66 | 0.440 | 0.642 / 0.542 | +0.60 | 0.393 | −0.08 | 0.372 | 4.4 % / 1.39 |
| **BASE 0.992/0.985** | 73.30 | +0.32 | 0.310 | +0.75 | 0.407 | 0.694 / 0.581 | +0.88 | 0.398 | +0.38 | 0.320 | 5.6 % / 1.20 |
| tied 0.90 | 73.15 | +0.17 | 0.339 | +0.52 | 0.512 | 0.664 / 0.627 | +0.69 | 0.523 | +0.15 | 0.346 | 3.3 % / 1.39 |
| tied 0.95 | 73.18 | +0.20 | 0.329 | +0.61 | 0.465 | 0.647 / 0.582 | +0.73 | 0.460 | +0.28 | 0.338 | 3.3 % / 1.39 |
| tied 0.97 | 73.26 | +0.28 | 0.322 | +0.74 | 0.437 | 0.654 / 0.570 | +0.83 | 0.429 | +0.25 | 0.333 | 5.6 % / 1.09 |
| tied 0.98 | 73.30 | +0.34 | 0.318 | +0.72 | 0.422 | 0.672 / 0.567 | +0.85 | 0.414 | +0.26 | 0.328 | 4.4 % / 1.09 |
| tied 0.985 | 73.29 | +0.30 | 0.315 | +0.71 | 0.416 | 0.687 / 0.576 | +0.88 | 0.408 | +0.27 | 0.325 | 6.7 % / 1.11 |
| tied 0.99 | 73.34 | +0.35 | 0.312 | +0.76 | 0.411 | 0.703 / 0.594 | +0.86 | 0.403 | +0.37 | 0.321 | 3.3 % / 1.20 |
| tied 0.992 | 73.30 | +0.32 | 0.310 | +0.78 | 0.411 | 0.709 / 0.606 | +0.81 | 0.401 | +0.42 | 0.320 | 4.4 % / 1.20 |
| tied 0.995 | 73.37 | +0.37 | 0.306 | +0.80 | 0.412 | 0.728 / 0.632 | +0.83 | 0.402 | +0.52 | 0.315 | 3.3 % / 1.09 |
| tied 0.998 | 73.34 | +0.36 | 0.303 | +0.81 | 0.426 | 0.749 / 0.673 | +0.88 | 0.414 | +0.37 | 0.311 | 3.3 % / 1.09 |
| tied 0.999 | 73.41 | +0.43 | 0.301 | +0.80 | 0.437 | 0.760 / 0.691 | +0.85 | 0.425 | +0.47 | 0.310 | 3.3 % / 1.09 |
| tied 1.0 (no forgetting) | 73.41 | +0.41 | 0.301 | +0.74 | 0.453 | 0.763 / 0.705 | +0.86 | 0.439 | +0.52 | 0.309 | 2.2 % / 1.09 |

* Budget: spend > 1.05·B happens **only** in the spike regime (bills ×10 after the decision; no forecaster can see them). Spend > 1.00·B
  (≤ 1 % overshoot allowed by the hard-cap reserve) occurs in 11–57 % of streams for every method incl. PD-Base; not γ-driven. No consistent γ trend in overruns (n = 90 streams; 2–6 streams per cell).
* Adaptation: no configuration recovers 80 % of the step shift within 750 queries (≤ 5.6 % of streams reach it; final recovered fraction 0.16–0.25 for BiCaR, 0.45 for EWMA-PM)
  because the shocked arms are rarely chosen afterwards (bandit censoring) and ridge shrinkage caps recovery. Post-shock MAE (50/150) is the informative speed metric.

### Validation selection (no test peeking)
Mean VAL matched-spend gain over 4 regimes is flat: all 30 (γ_sh, γ_m) pairs with γ ≥ 0.97 lie in 0.25–0.32 pp.
Top: (0.995, 0.985) = 0.3185, **BASE (0.992, 0.985) = 0.3163 (2nd of 30)**; best tied γ\* = 0.998 (0.3060), tied 1.0 = 0.3051, tied 0.95 = 0.2508, tied 0.90 = 0.2144.
Selecting by VAL log-MAE gives tied γ\* = 0.992.

### Paired TEST contrasts (all regimes pooled; 95 % cluster-bootstrap CI over 10 domains)
| contrast | matched-spend Δ (pp) | CI | wins | log-MAE Δ | CI |
|---|---|---|---|---|---|
| BASE − PD-Base | **+0.584** | [+0.332, +0.840] | 9/10 | −0.261 | [−0.385, −0.157] |
| γ = 1.0 − BASE | +0.048 | [−0.055, +0.130] | 7/10 | **+0.014** | [+0.005, +0.023] |
| VAL-selected tied 0.998 − BASE | +0.020 | [−0.059, +0.100] | 6/10 | +0.004 | [−0.001, +0.008] |
| VAL-selected pair (0.995, 0.985) − BASE | +0.022 | [−0.021, +0.063] | 7/10 | −0.003 | [−0.005, −0.002] |
| tied 0.95 − BASE | **−0.128** | [−0.269, −0.005] | 1/10 | +0.036 | [+0.029, +0.043] |
| EWMA-PM − BASE | −0.270 | [−0.707, +0.090] | 4/10 | +0.036 | [+0.002, +0.077] |

γ = 1.0 − BASE by regime (log-MAE Δ): stationary −0.009, spikes −0.011 (no forgetting slightly better), **step +0.046, drift +0.029** (forgetting better);
matched-spend Δ: +0.09, +0.14, −0.02, −0.02 — none significant.

## 5. γ × μ interaction
Per block, exponentially-weighted ridge solves w = (Σ γ^{t−s} ψψᵀ + μI)⁻¹ Σ γ^{t−s} ψ y.
* Effective memory N_eff = 1/(1−γ) (∞ at γ = 1). At steady state the Gram ≈ N_eff·E[ψψᵀ], so the ridge acts like μ/N_eff = **μ(1−γ)** relative to the data.
* Intercept-only step response after k post-shock visits (n pre-shock visits): f = (1−γ^k)/(1−γ) ÷ [(1−γ^{n+k})/(1−γ) + μ] → **1/(1+μ(1−γ))** as k,n → ∞ (γ < 1).
  BASE: μ_sh(1−γ_sh) = 0.24, μ_m(1−γ_m) = 0.225 → asymptotic recovery ≈ 0.81 / 0.82 per block.
* At γ = 1: f = k/(n+k+μ) — no permanent shrinkage asymptotically, but the estimate is **diluted by all pre-shock history** (≈ 50 % after 750 more visits), so γ = 1 trades shrinkage for slow tracking. The "γ → 1 removes shrinkage" statement is only true as T → ∞.

TEST matched-spend gain vs PD (mean of stationary + step), tied γ, μ_sh = μ_m = μ:

| γ \ μ | 1 | 5 | 15 | 30 | 100 |
|---|---|---|---|---|---|
| 0.95 | 0.409 | 0.489 | 0.503 | 0.388 | 0.292 |
| 0.985 | 0.594 | 0.552 | 0.549 | 0.462 | 0.434 |
| 0.992 | 0.597 | 0.631 | 0.603 | 0.561 | 0.427 |
| 0.998 | 0.545 | 0.618 | 0.618 | 0.611 | 0.447 |
| 1.0 | 0.526 | 0.570 | 0.670 | 0.586 | 0.562 |

Step regime: final recovered fraction falls monotonically with μ(1−γ) (e.g. γ = 0.95: 0.39 → 0.06 from μ = 1 → 100) and step matched-spend gain drops once μ(1−γ) ≳ 0.2–0.5
(γ = 0.95, μ = 100: +0.35 vs γ = 0.992, μ = 5: +0.83). Small γ is only usable with small μ; large μ is only usable with γ near 1.
VAL ranking of the same grid (best: γ = 1, μ = 100; worst: γ = 0.95, μ = 1) agrees with TEST only at the extremes. Inside the plateau, differences are noise.

## 6. Verdict
1. **Is forgetting needed?** For *cost accuracy under change*: yes. Removing it (γ = 1) significantly worsens log-MAE after a tariff step (+0.046) and under drift (+0.029), and post-shock MAE at 150 queries rises from 0.581 to 0.705.
   For *routing quality at matched spend at T = 1500*: not detectably. γ = 1 vs BASE is +0.05 pp, CI [−0.06, +0.13].
2. **Is the specific value needed?** No. Every γ in [0.97, 1.0] is statistically indistinguishable on routing quality. Too-fast forgetting (γ ≤ 0.95) is significantly worse (−0.13 pp, 1/10 wins). The values are **sufficient, not necessary**.
3. **Two separate γ's?** Not supported. Tied 0.992/0.992 = +0.583 vs BASE +0.584 (TEST) and 0.303 vs 0.316 (VAL). The γ_sh ≠ γ_m distinction adds a hyperparameter with no measurable benefit.
4. **Recommendation: RETAIN 0.992/0.985 in the frozen thesis configuration; do not replace and do not eliminate.** VAL ranks BASE 2nd of 30 (0.002 pp from the top). Switching to the VAL winner gives no significant TEST gain (+0.02 pp).
   γ = 1 gives no significant quality gain, loses shock/drift cost tracking, and leaves the bounded-Gram regime that the repo's stability argument (`src/theory/hijacking_theory.py`, assumes γ ∈ (0,1)) relies on.
   **Change the justification text.** Describe the values as dev-time heuristics (D06) that a post-hoc validation sweep found on a flat plateau (γ ∈ [0.97, 1]). Do not describe them as tuned optima, and do not claim the separate shared/per-model values matter.
   Optional future simplification: a single tied γ ≈ 0.99 (one fewer knob) with no measurable cost.
