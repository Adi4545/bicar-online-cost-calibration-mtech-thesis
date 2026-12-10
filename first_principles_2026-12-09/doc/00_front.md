---
title: "BiCaR from First Principles"
subtitle: "Every constant, formula, theorem, metric and test: what it is, why it is there, where it came from, and when it fails"
date: "2026-12-09 (Asia/Calcutta)"
---

# How to read this guide

This guide answers one question for every knob, formula and test in the BiCaR repository: **what is it, why is it there, why this value, and when does it break?**

- **Part A** is the inventory: every tunable constant with file:line and provenance.
- **Part B** derives every formula, gives a worked numeric example, and lists alternatives.
- **Part B (cont.)** gives the theorem proofs with synthetic checks, then the metrics and statistical tests.
- **Part C** reports the experiments that were actually run: one-at-a-time sweeps, component ablations at matched spend, synthetic theorem checks, real-fold guard/pacer checks, the kandk analysis and the ML / DL / embedding predictor benchmark.
- Then come a parameter summary table, a chapter on why things fail, and a viva Q&A bank.

**Rules followed.**
- No number is quoted unless it is in a CSV under `first_principles_2026-12-09/results/`, or in a cited repository document.
- Provenance that is not recorded is written as "no recorded justification".
- Everything is local: branch `verified-2026-12-10`, nothing pushed.
- Not included because they had not finished: the 900-stream robustness/statistics grid (exp_C) and the real-fold failure-mode grid (exp_D). The component-ablation grid (exp_B) finished on 2026-12-10 at 14:33 IST and is included (C2).

**Environment.** Pinned Python 3.11.18 (numpy 1.24.3, scipy 1.11.1, sklearn 1.3.0) is primary.

## Executive summary of findings

1. **η is the only fragile core constant.** Over η ∈ [0.001, 0.5], BiCaR-Hier quality spans 11.2 pp. The frozen 0.02 is 1.06 pp below the best value in the sweep (0.002). Every other core constant moves quality by ≤ 0.24 pp.
2. **η = 0.02 was chosen after the Stage-F development pilot** (λ overshoot at 0.25), i.e. on the same benchmarks. Most other constants have no recorded justification at all (reserve 0.5, slack 1.15, pathwise exponent 1.5, λ_max, β, resolve_every, EWMA γ/μ, T, π_OOD, budgets).
3. **There is no "85th quantile" in the code.** "omega85" is the notebook version "Omega 8.5". The "0.08" is the HGB learning rate (and ADP-HT α), not a pacer η.
4. **The OGD regret estimate agrees with the sweep.** With a validated λ₀ the optimal step is about 10^-^3, smaller than 0.02.
5. **The loop-gain calculation predicts the collapse.** Median G = 0.42 at η = 0.02 but 1.67 at 0.08 (oscillatory regime).
6. **The ridge anchor buys stability with permanent shrinkage.** A step shift is learned only to 1/(1 + μ(1 − γ)): 80.6% shared, 81.6% per-model, 90.9% EWMA-PM. This is why the BiCaR-Hier gain over PD shrinks as T grows (0.24 pp at T = 750 → 0.10 pp at T = 6000).
7. **The per-model block and the non-ASCII covariate are not what drives the mixed-grid gain.** Switching the per-model block off (μ_m = 10^4) costs nothing (+0.06 pp). The covariate choice among (), (0,), (3,), all 10 moves quality ≤ 0.06 pp.
8. **Validation-quantile guards do not transfer to OOD.** q95 covers 95% of ID bills but 78% of OOD bills (median); MBPP OOD 0.1% at q99. The ex-ante cap overruns in 21% of streams at q95 and 0–0.8% at the validation max.
9. **Theorems check out in simulation** (Prop 1, Obs 1, Thm 1 incl. its run-length scope, Props 2–5, the leakage constant).
10. **The kandk outlier dominates the X4v2 LODO tariff mean** (+33.4 pp; without it −0.28 pp; median −0.11 pp). It combines a bimodal quality ladder with a heterogeneous tariff design.

