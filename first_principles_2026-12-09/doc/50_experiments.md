# Part C — Experiments run for this guide

**Setup.**
- **Environment:** the pinned Python 3.11.18 environment (the one that reproduces the committed results).
- **Reduced grid:** the 10 thesis LODO domains × bf ∈ {0.10, 0.20, 0.35} × schedules {mixed_uniform, ood_front_burst, ood_mid_burst} × seeds {0, 1, 2} = 270 streams per configuration. T=1500, π_OOD=0.40, split_seed=101.
- **Code paths:** the repository's own `run_bicar_policy`, called through a parametrised copy (`scripts/fp_bicar.py`) that differs only in exposing the hard-coded literals 0.25/0.40/100/0.5/1.5/1.15/20 as knobs. With the default knobs it is bit-identical to the repository function (self-test passed for modes none/hier/unbounded_rls × pacers pd_base/pathwise).

All numbers below are from `results/`; runtimes are in `logs/runtimes.tsv`.

## C1. One-at-a-time sweeps

![eta](../figures/sweep_eta.png)

| Parameter | Chosen | Best in sweep | Quality at chosen (pp) | Best − chosen (pp) | Range over sweep (pp) | Class |
|---|---|---|---|---|---|---|
| T | 1500 | 1500 | 73.42 | 0.000 | 0.180 | near-optimal |
| aff_slack | 1.15 | 1000000000.0 | 73.42 | 0.002 | 0.002 | flat |
| clip_corr | (-2.2, 2.5) | (-1, 1) | 73.42 | 0.037 | 0.087 | flat |
| clip_y | 3 | 1 | 73.42 | 0.027 | 0.130 | flat |
| ema_beta | 0.1 | 0.01 | 72.52 | 0.435 | 1.214 | moderate |
| eta | 0.02 | 0.002 | 73.42 | 1.059 | 11.210 | fragile |
| ewma_gamma_pm | 0.95 | 0.999 | 73.20 | 0.036 | 0.065 | flat |
| ewma_reg_pm | 2.0 | 20.0 | 73.20 | 0.084 | 0.084 | flat |
| gamma_m | 0.985 | 0.9 | 73.42 | 0.056 | 0.069 | flat |
| gamma_sh | 0.992 | 1.0 | 73.42 | 0.008 | 0.181 | near-optimal |
| hard_cap | True | False | 73.42 | 0.018 | 0.018 | flat |
| lam_init_mult | 1.0 | 0.0 | 73.42 | 0.008 | 0.082 | flat |
| lam_max_num | 100 | 3 | 73.42 | 0.000 | 0.001 | flat |
| pathwise_exp | 1.5 | 0.0 | 73.36 | 0.010 | 0.038 | flat |
| pi_ood | 0.4 | 0.0 | 73.42 | 7.022 | 14.090 | fragile |
| pm_cols | (3,) | (0,) | 73.42 | 0.031 | 0.060 | flat |
| reg_m | 15 | 10000.0 | 73.42 | 0.058 | 0.182 | near-optimal |
| reg_sh | 30 | 10 | 73.42 | 0.083 | 0.239 | near-optimal |
| reserve_factor | 0.5 | 0.0 | 73.42 | 0.000 | 0.002 | flat |
| resolve_every | 5 | 10 | 73.42 | 0.020 | 0.060 | flat |
| warmup_resolve | 20 | 5 | 73.42 | 0.017 | 0.058 | flat |

### η (dual step)
- **Absolute quality.** BiCaR-Hier peaks at η=0.002 (74.47%). At the frozen 0.02 it is 73.42%, and at 0.5 it is 63.26%.
- **Budget use.** Mean BR falls with η, from 0.999 (η=0.001) to 0.936 (η=0.5). The hard-cap reserve forces the cheapest arm in the terminal steps, and a noisy price spends less overall. Both pacers lose quality as η grows, so most of that loss is *under-spending plus oscillation* (Prop 3), not calibration.
- **Relative gain Hier−PD.** It stays within +0.15 to +0.24 pp for η≤0.02, and turns negative from η=0.05 (−0.04 pp, −0.17 at η=0.5).
- **Domain heterogeneity.**

| Domain | Hier−PD at η=0.001 | Hier−PD at η=0.02 |
|---|---|---|
| MBPP | +2.10 | −0.25 |
| GSM8K | +0.95 | +0.27 |
| MMLU-Pro | −0.19 | +0.69 |
| RAGBench | +0.15 | +0.54 |

  No single η is best for every domain. The X4v2 rule "tune η on id_val with BR≤1.05" would choose a smaller η than 0.02 on this evidence.
- **Verdict: FRAGILE.** The value was set after the Stage-F dev pilot (provenance row d). The OGD regret estimate of §B2 (η*≈10^-^3) agrees.

### Forgetting and ridge (γ_sh, γ_m, μ_sh, μ_m)
- **γ_sh:** range 0.18 pp over [0.9, 1.0]; best at 1.0 (no forgetting). Near-optimal / robust.
- **γ_m:** range 0.07 pp. Flat.
- **μ_sh:** best at 10 (0.08 pp above the chosen 30). At μ→10^4 the gain vanishes: the shared block is switched off. Range 0.24 pp.
- **μ_m:** monotonically increasing; the best is μ_m=10^4, i.e. the per-model block is off, +0.06 pp over the chosen 15. On this mixed-domain grid the per-model block does not pay for itself.

### Clips (clip_y, clip_corr)
- **clip_y:** best at 1 (range 0.13 pp). clip_y=0.25 hurts the log-MAE (0.386 vs 0.297).
- **clip_corr:** the best bound is (−1, 1), +0.04 pp. Bounds wider than ±2.2 are *exactly* equal, so the applied-correction clip is almost never active on these streams.

### resolve_every, warm-up resolve, λ_max, λ₀ multiplier
- **resolve_every** (range 0.06 pp) and **warm-up resolve** (0.06 pp): flat.
- **λ_max:** identical from 3 to 10^4. Only λ_max=1/b is slightly different (−0.008 gain). The cap is inert.
- **λ₀ multiplier:**
  - Range 0.08 pp over [0, 10]×.
  - λ₀ = 0 (cold start) gives 73.42%, the same as the validated λ₀ (73.42%).
  - 10× λ₀ under-spends (BR 0.981).
  - So λ₀ calibration matters little at T=1500 with η=0.02. It would matter more at very small η.

### Hard-cap reserve, affordability slack, hard cap on/off
- **Reserve factor 0–5:** quality range 0.002 pp, fallback rate 0.11–0.12%. Flat / inert.
- **Affordability slack 1.0–$10^9$:** range 0.002 pp. Flat.
- **Hard cap on vs off:** 73.42% vs 73.43%, BR 0.9912 vs 0.9916. The reserve guard almost never fires on the LODO mixed grid (fallback ≈ 0.1%).

### Pathwise exponent, EMA β, per-model covariates, EWMA baseline parameters

![pathwise](../figures/sweep_pathwise_exp.png)

![pm_cols](../figures/sweep_pm_cols.png)

- **Pathwise exponent 0–3:** range 0.04 pp; the best is 0 (no remaining-budget pressure). Flat.
- **EMA β 0.01–1 (EMA pacer, η = 0.05):** range 1.21 pp. Quality falls monotonically as β grows: 72.96% at 0.01, 72.52% at 0.10, 71.74% at 1.0, which equals the PD pacer at η = 0.05. Larger β means less smoothing, so more noisy price. The frozen 0.10 is 0.44 pp below the best.
- **pm_cols (per-model covariates):**
  - Intercept only (): 73.41%; chosen (3,) 73.42%; (0,) 73.45%; all 10 surface features 73.42%. Range 0.06 pp.
  - On Chinese-Eval the gain vs PD is +0.56 (intercept only), +0.64 ((3,)), +0.97 (all 10). So the single non-ASCII covariate is not what drives the Chinese-Eval gain; the shared context does most of it.
- **EWMA-PM γ_pm 0.5–1 and μ_pm 0–100:** range 0.07–0.08 pp. At the frozen (0.95, 2) EWMA-PM is 0.07 pp *below* PD-Base in raw quality on this grid. μ_pm = 20 gives +0.02 pp over PD.

### Stream, budget and feature sweeps (T, π_OOD, bf, Ridge α, SVD dims, ctx SVD dims, max_features)

![T](../figures/sweep_T.png)

![pi_ood](../figures/sweep_pi_ood.png)

**Horizon T** (300 → 6000):

| T | Hier − PD (pp) | EWMA-PM − PD (pp) |
|---|---|---|
| 300 | +0.19 | +0.07 |
| 750 | +0.24 | +0.01 |
| 1500 (frozen) | +0.16 | −0.07 |
| 3000 | +0.14 | −0.07 |
| 6000 | +0.10 | −0.09 |

The relative gain of BiCaR-Hier over PD-Base *shrinks* with horizon. Absolute quality is almost flat (73.24–73.42%). This is consistent with the finite-sample shrinkage of the ridge anchor: a longer stream does not remove the permanent bias.

**OOD mixture π_OOD** (0 → 0.8): absolute quality falls from 80.4% to 66.3%, because OOD domains are harder and their costs are mis-predicted. Hier − PD stays between +0.06 and +0.23 pp. EWMA-PM − PD falls from +0.10 to −0.26 pp.

![bf](../figures/sweep_bf.png)

**Budget fraction bf** (0.03 → 0.90, `results/sweeps/sweep_bf.csv`; mean over the 90 streams per value):

| bf | BiCaR-Hier | PD-Base | Hier − PD (pp) | EWMA-PM − PD (pp) |
|---|---|---|---|---|
| 0.03 | 65.24% | 65.25% | −0.01 | −0.81 |
| 0.05 | 67.74% | 67.95% | −0.20 | −0.47 |
| 0.1 | 70.57% | 70.48% | +0.09 | −0.27 |
| 0.2 | 73.81% | 73.63% | +0.18 | +0.02 |
| 0.35 | 75.87% | 75.67% | +0.20 | +0.05 |
| 0.5 | 77.06% | 76.94% | +0.12 | −0.01 |
| 0.7 | 77.97% | 77.85% | +0.13 | +0.03 |
| 0.9 | 78.61% | 78.58% | +0.03 | −0.05 |

Across bf the BiCaR-Hier gain over PD-Base stays within −0.20 to +0.20 pp; it is slightly negative at the tightest budgets (bf 0.03–0.05) and positive at bf 0.10–0.70.

![sweep_ridge_alpha](../figures/sweep_ridge_alpha.png)

![sweep_svd_dim](../figures/sweep_svd_dim.png)

![sweep_ctx_svd_dim](../figures/sweep_ctx_svd_dim.png)

![sweep_max_features](../figures/sweep_max_features.png)

**Feature and predictor sweeps** (Ridge α, SVD dims, ctx SVD dims, TF-IDF max_features; `results/sweeps/sweep_{ridge_alpha,svd_dim,ctx_svd_dim,max_features}.csv`; mean over the 270 streams per value):

| Sweep | Value | BiCaR-Hier | Hier − PD (pp) | EWMA-PM − PD (pp) |
|---|---|---|---|---|
| Ridge α (predictor) | 0.1 | 73.44% | +0.18 | -0.13 |
| Ridge α (predictor) | 1 | 73.44% | +0.19 | -0.05 |
| Ridge α (predictor) | 3 | 73.39% | +0.16 | -0.03 |
| Ridge α (predictor) | 10 (chosen) | 73.42% | +0.15 | -0.07 |
| Ridge α (predictor) | 30 | 73.45% | +0.13 | -0.10 |
| Ridge α (predictor) | 100 | 73.45% | +0.10 | -0.00 |
| Ridge α (predictor) | 1000 | 73.81% | +0.21 | +0.01 |
| SVD dims (predictor features) | 8 | 72.26% | +0.22 | +0.03 |
| SVD dims (predictor features) | 16 | 73.05% | +0.07 | -0.04 |
| SVD dims (predictor features) | 32 | 73.17% | +0.14 | +0.02 |
| SVD dims (predictor features) | 48 (chosen) | 73.42% | +0.15 | -0.07 |
| SVD dims (predictor features) | 96 | 73.51% | +0.14 | +0.03 |
| ctx SVD dims (BiCaR online context) | 1 | 73.37% | +0.11 | -0.07 |
| ctx SVD dims (BiCaR online context) | 2 | 73.42% | +0.16 | -0.07 |
| ctx SVD dims (BiCaR online context) | 4 | 73.46% | +0.20 | -0.07 |
| ctx SVD dims (BiCaR online context) | 8 (chosen) | 73.42% | +0.15 | -0.07 |
| ctx SVD dims (BiCaR online context) | 16 | 73.41% | +0.15 | -0.07 |
| ctx SVD dims (BiCaR online context) | 32 | 73.44% | +0.18 | -0.07 |
| TF-IDF max_features | 1000 | 73.52% | +0.14 | -0.06 |
| TF-IDF max_features | 3000 | 73.46% | +0.15 | -0.01 |
| TF-IDF max_features | 10000 (chosen) | 73.42% | +0.15 | -0.07 |
| TF-IDF max_features | 30000 | 73.40% | +0.15 | -0.02 |

Absolute BiCaR-Hier quality across these sweeps: Ridge α (predictor) spans 0.42 pp; SVD dims (predictor features) spans 1.25 pp; ctx SVD dims (BiCaR online context) spans 0.09 pp; TF-IDF max_features spans 0.11 pp. The SVD-dim drop at 8 hits every method alike (PD-Base 72.04%, EWMA-PM 72.08%, TrueC 73.12%), so it is a weaker predictor, not a calibration effect. The Hier − PD gain stays within +0.07 to +0.22 pp across all four sweeps, so none of these feature settings changes the calibration conclusion.

## C2. Component ablations at matched spend

Grid (`scripts/exp_B_ablations.py` → `results/ablations_streams.csv`, finished 2026-12-10 14:33 IST): 10 LODO domains × bf ∈ {0.05, 0.10, 0.15, 0.20, 0.275, 0.35, 0.50} × 3 schedules × seeds 0–2, 18 methods (11,340 rows, no missing values). Each method's quality-vs-realised-spend curve is compared on the common realised-spend interval (`stats_repaired.common_interval_multi_contrast`), pairwise against PD-Base, then averaged within each domain and across the 10 domain clusters, with a cluster bootstrap 95% CI (`scripts/exp_H_analysis.py` → `results/summary/ablations.md`, `figures/ablations_matched_spend.png`).

| Method | Matched-spend Δ vs PD-Base (pp) | 95% CI | Domains won | Wilcoxon p |
|---|---|---|---|---|
| LP-oracle (clairvoyant) | +23.910 | [+20.533, +27.076] | 9/9 | 0.004 |
| TrueC-PD (leaky oracle) | +0.771 | [+0.359, +1.202] | 10/10 | 0.002 |
| BiCaR-Shared | +0.182 | [+0.087, +0.292] | 10/10 | 0.002 |
| BiCaR-Hier-InterceptOnly | +0.139 | [−0.010, +0.288] | 6/10 | 0.322 |
| BiCaR-Hier-NoCap | +0.131 | [−0.019, +0.285] | 4/10 | 0.557 |
| BiCaR-Hier | +0.119 | [−0.036, +0.278] | 4/10 | 0.557 |
| BiCaR-Hier-Clip | +0.119 | [−0.038, +0.280] | 4/10 | 0.557 |
| Unbounded-RLS | +0.104 | [−0.110, +0.319] | 6/10 | 0.492 |
| BiCaR-Hier+Pathwise | +0.040 | [−0.110, +0.194] | 4/10 | 0.770 |
| PD-Base-NoCap | +0.020 | [+0.007, +0.039] | 10/10 | 0.002 |
| BiCaR-PerModel | +0.002 | [−0.152, +0.162] | 4/10 | 0.770 |
| Pathwise | −0.065 | [−0.127, −0.007] | 2/10 | 0.049 |
| EWMA-PM | −0.069 | [−0.268, +0.139] | 3/10 | 0.492 |
| RunAvg-PM | −0.085 | [−0.300, +0.129] | 3/10 | 0.492 |
| BiCaR-Hier+EMA | −0.621 | [−0.895, −0.388] | 0/10 | 0.002 |
| EMA-pacer | −0.751 | [−0.909, −0.591] | 0/10 | 0.002 |
| Static-lambda0 | −3.884 | [−8.390, −0.696] | 4/10 | 0.084 |

- The LP-oracle row covers 9/9 domains: in MMLU the LP curve and the PD-Base curve have no common realised-spend interval.
- **Reading.** On this stationary mixed grid, BiCaR-Shared is the best non-oracle method at matched spend: +0.182 pp vs PD-Base, 95% CI [+0.087, +0.292], 10/10 domains, Wilcoxon p = 0.002. BiCaR-Hier is +0.119 pp vs PD-Base, but its CI [−0.036, +0.278] includes 0 and it wins only 4/10 domains. The EWMA pacer variants lose 0.62–0.75 pp, and a static λ₀ loses 3.88 pp.

![ablations_matched_spend](../figures/ablations_matched_spend.png)
- This grid has no tariff shift. It does not measure the tariff-shift gains of online calibration reported in C6 (tariff-shift regime) and in the review-fix results.

## C4. Synthetic ground-truth checks

Covered result by result in the theorem chapter (Part B cont.). Figures:

![syn_obs1_thm1_prop2](../figures/syn_obs1_thm1_prop2.png)

![syn_prop3_prop4](../figures/syn_prop3_prop4.png)

![syn_leakage_ewma_pacer](../figures/syn_leakage_ewma_pacer.png)

![syn_tails_prop5](../figures/syn_tails_prop5.png)

## C4b. Real-fold checks: quantile guards, ex-ante cap, pacer gain, Jensen

![real_guard_cap](../figures/real_guard_cap.png)

**Guard coverage** (median over 10 folds; validation quantile → empirical coverage):

| quantile | cov_id | cov_ood | median_u |
|---|---|---|---|
| 0.5 | 0.674 | 0.502 | 1.0 |
| 0.75 | 0.762 | 0.562 | 1.083 |
| 0.9 | 0.901 | 0.671 | 1.261 |
| 0.95 | 0.95 | 0.782 | 1.514 |
| 0.99 | 0.99 | 0.958 | 2.374 |
| 1.0 | 1.0 | 1.0 | 25.374 |

OOD coverage by domain (`summary/guard_coverage_ood_by_domain.md`): at q = 0.99, MBPP OOD 0.001 and GSM8K OOD 0.084. The validation quantile is meaningless when the OOD shift moves the whole cost distribution (MBPP median ρ ≈ 6).

**Ex-ante cap, quantile level:**

| calibrator | quantile | quality | abstain | br | overrun | bound_viol |
|---|---|---|---|---|---|---|
| ewma_pm | 0.5 | 71.842 | 0.002 | 0.999 | 35.0 | 0.482 |
| ewma_pm | 0.75 | 71.844 | 0.002 | 0.999 | 34.167 | 0.388 |
| ewma_pm | 0.9 | 71.864 | 0.002 | 0.999 | 25.0 | 0.223 |
| ewma_pm | 0.95 | 71.864 | 0.002 | 0.999 | 20.833 | 0.146 |
| ewma_pm | 0.99 | 71.9 | 0.001 | 0.998 | 10.0 | 0.057 |
| ewma_pm | 1.0 | 71.855 | 0.0 | 0.983 | 0.833 | 0.0 |
| identity | 0.5 | 71.917 | 0.002 | 0.998 | 28.333 | 0.457 |
| identity | 0.75 | 71.917 | 0.002 | 0.998 | 26.667 | 0.36 |
| identity | 0.9 | 71.934 | 0.002 | 0.997 | 24.167 | 0.223 |
| identity | 0.95 | 71.93 | 0.002 | 0.998 | 20.833 | 0.167 |
| identity | 0.99 | 71.976 | 0.002 | 0.997 | 12.5 | 0.106 |
| identity | 1.0 | 72.009 | 0.0 | 0.985 | 0.0 | 0.0 |

**Pacer loop gain** (median over folds and budgets):

| eta | G | pred_lam_sd_rel | settle_steps |
|---|---|---|---|
| 0.005 | 0.104 | 0.539 | 9.589 |
| 0.02 | 0.418 | 1.299 | 2.397 |
| 0.08 | 1.672 | 7.075 | 0.599 |
| 0.25 | 5.224 | 13922073.251 | 0.192 |

G crosses 1 between η = 0.02 (0.42) and η = 0.08 (1.67), i.e. the onset of oscillation predicted by the linearisation.


## C6. ML vs DL vs embedding predictor benchmark (10 LODO folds)

Setup and caveats: `results/embeddings_check/SUMMARY.md`. 79,493 unique prompts; all-MiniLM-L6-v2 frozen embeddings; MLP = repo `MLPRegressor` (128, 64), α = 1e-2, max_iter 40, early stopping, Duan smearing. No fine-tuned transformer was benchmarked.

**Predictor accuracy** (fold means):

| Predictor | ID Q MAE | ID top-1 hit | ID log-cost MAE | OOD Q MAE | OOD top-1 hit | OOD log-cost MAE |
|---|---|---|---|---|---|---|
| ML: TF-IDF Ridge | 0.3025 | 83.2% | 0.276 | 0.4119 | 77.6% | 0.723 |
| ML: TF-IDF HGB | 0.2963 | 83.2% | 0.218 | 0.4059 | 76.0% | 0.506 |
| DL: TF-IDF MLP | 0.2959 | 81.4% | 0.251 | 0.4041 | 75.6% | 0.704 |
| Embedding: MiniLM Ridge | 0.3016 | 81.8% | 0.290 | 0.4052 | 74.6% | 0.557 |
| DL + Embedding: MiniLM MLP | 0.3031 | 78.0% | 0.346 | 0.4126 | 71.3% | 0.630 |

**Downstream routing quality** (fold means):

| Regime | Predictor | PD-Base | EWMA-PM | BiCaR-Hier |
|---|---|---|---|---|
| Stationary | ML: TF-IDF Ridge | 73.04% | 73.12% | 73.38% |
| Stationary | ML: TF-IDF HGB | 72.44% | 72.17% | 72.45% |
| Stationary | DL: TF-IDF MLP | 71.67% | 71.71% | 72.06% |
| Stationary | Embedding: MiniLM Ridge | 70.96% | 70.96% | 71.28% |
| Stationary | DL + Embedding: MiniLM MLP | 69.33% | 69.20% | 69.34% |
| Tariff shift | ML: TF-IDF Ridge | 75.59% | 77.12% | 77.25% |
| Tariff shift | ML: TF-IDF HGB | 74.99% | 76.62% | 76.48% |
| Tariff shift | DL: TF-IDF MLP | 74.05% | 75.75% | 75.72% |
| Tariff shift | Embedding: MiniLM Ridge | 73.55% | 75.59% | 75.25% |
| Tariff shift | DL + Embedding: MiniLM MLP | 70.96% | 73.06% | 72.79% |

**Result.** TF-IDF Ridge is the best arm ranker (top-1 83.2% ID, 77.6% OOD) and gives the best routing in both regimes. TF-IDF HGB has the lowest log-cost MAE (0.218 ID, 0.506 OOD) but routes slightly below TF-IDF Ridge. Both MLP variants and the frozen MiniLM embeddings route below TF-IDF Ridge. Under tariff shift, online calibration (EWMA-PM, BiCaR-Hier) still improves over PD-Base on every predictor, including the MLP variants.

