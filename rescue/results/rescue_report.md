# BiCaR Scientific Rescue Statistical & Empirical Report (v3.0 Holm-Repaired)

**Simplification Trigger (Literal Boolean):** `False` | **Statistical Verdict:** `SUBSTANTIVELY_FIRED_ON_ACCURACY`

```json
{
  "fired": false,
  "literal_boolean_note": "False solely due to noisy retrospective S1 HistGBR mixed (+0.089 pp, exact Wilcoxon p=0.7695, flips to -0.020 pp excl. dev domain Chinese-Eval).",
  "statistically_fired": true,
  "verdict": "SUBSTANTIVELY_FIRED_ON_ACCURACY",
  "action_taken": "Followed simplification directive: demoted BiCaR-Hier-Clip; reframed around Option C/E Complementary Mechanisms & Regime Boundaries.",
  "BiCaR_Hier_Clip_minus_EWMA_S1_HGB_mixed": 0.000886,
  "BiCaR_Hier_Clip_minus_EWMA_S1_HGB_mixed_p": 0.769531,
  "BiCaR_Hier_Clip_minus_EWMA_FB_Ridge_mixed": -0.000954,
  "BiCaR_Hier_Clip_minus_EWMA_FB_HGB_mixed": -0.000396,
  "BiCaR_Hier_Clip_minus_EWMA_FB_Shocks_n4": -0.000341,
  "BiCaR_Hier_Clip_minus_EWMA_S2B_Drift_n5": -0.001933,
  "BiCaR_Hier_Clip_minus_EWMA_Pooled_n9_Shocks": -0.001226,
  "BiCaR_Hier_Clip_minus_EWMA_Pooled_n9_Shocks_p": 0.011719,
  "BiCaR_Shared_minus_EWMA_S1_HGB_mixed": 0.001916,
  "BiCaR_Shared_minus_EWMA_FB_HGB_mixed": -0.001254
}
```

## Holm-Bonferroni Corrected Primary Families (`holm_bonferroni()` active)

See `results/tables/table11_master_holm_multilevel.md` and `rescue/results/rescue_summary.json` (`holm_corrected_families`) for full multi-level Holm-corrected p-values and cluster 95% CIs.

## Table 7 — Multi-Split Clustered LODO (Ridge & HistGBR, S1 & Blind FusionBench)

| Benchmark, Backbone, Schedule | Method | Mean $\Delta Q$ (pp) | Wins | Exact Wilcoxon $p$ | Cluster 95% CI (pp) |
|---|---|---:|:---:|---:|---:|
| SPROUT+RB (n=10), Ridge, Pooled | EWMA-PM | -0.076 | 3/10 | 0.4922 | [-0.320, +0.167] |
| SPROUT+RB (n=10), Ridge, Pooled | BiCaR-Shared | +0.225 | 7/10 | 0.0273 | [+0.081, +0.379] |
| SPROUT+RB (n=10), Ridge, Pooled | BiCaR-Hier | +0.149 | 6/10 | 0.1602 | [-0.037, +0.337] |
| SPROUT+RB (n=10), Ridge, Pooled | BiCaR-Hier-Clip | +0.155 | 6/10 | 0.1602 | [-0.028, +0.340] |
| SPROUT+RB (n=10), Ridge, mixed_uniform | EWMA-PM | -0.023 | 4/10 | 0.7695 | [-0.180, +0.137] |
| SPROUT+RB (n=10), Ridge, mixed_uniform | BiCaR-Shared | +0.333 | 7/10 | 0.1055 | [+0.052, +0.689] |
| SPROUT+RB (n=10), Ridge, mixed_uniform | BiCaR-Hier | +0.307 | 7/10 | 0.1309 | [+0.001, +0.681] |
| SPROUT+RB (n=10), Ridge, mixed_uniform | BiCaR-Hier-Clip | +0.314 | 7/10 | 0.1309 | [+0.008, +0.690] |
| SPROUT+RB (n=10), HistGBR, Pooled | EWMA-PM | +0.069 | 5/10 | 0.6953 | [-0.186, +0.348] |
| SPROUT+RB (n=10), HistGBR, Pooled | BiCaR-Shared | +0.234 | 7/10 | 0.1934 | [-0.006, +0.584] |
| SPROUT+RB (n=10), HistGBR, Pooled | BiCaR-Hier | +0.166 | 6/10 | 0.5566 | [-0.115, +0.580] |
| SPROUT+RB (n=10), HistGBR, Pooled | BiCaR-Hier-Clip | +0.162 | 6/10 | 0.5566 | [-0.122, +0.579] |
| SPROUT+RB (n=10), HistGBR, mixed_uniform | EWMA-PM | +0.068 | 6/10 | 0.6250 | [-0.203, +0.346] |
| SPROUT+RB (n=10), HistGBR, mixed_uniform | BiCaR-Shared | +0.260 | 7/10 | 0.2754 | [-0.031, +0.706] |
| SPROUT+RB (n=10), HistGBR, mixed_uniform | BiCaR-Hier | +0.162 | 7/10 | 0.4922 | [-0.153, +0.625] |
| SPROUT+RB (n=10), HistGBR, mixed_uniform | BiCaR-Hier-Clip | +0.157 | 7/10 | 0.4922 | [-0.160, +0.619] |
| FusionBench (n=8), Ridge, Pooled | EWMA-PM | +0.290 | 6/8 | 0.2500 | [-0.059, +0.802] |
| FusionBench (n=8), Ridge, Pooled | BiCaR-Shared | +0.223 | 8/8 | 0.0078 | [+0.123, +0.333] |
| FusionBench (n=8), Ridge, Pooled | BiCaR-Hier | +0.328 | 7/8 | 0.0234 | [+0.088, +0.690] |
| FusionBench (n=8), Ridge, Pooled | BiCaR-Hier-Clip | +0.328 | 7/8 | 0.0234 | [+0.088, +0.690] |
| FusionBench (n=8), Ridge, mixed_uniform | EWMA-PM | +0.371 | 8/8 | 0.0078 | [+0.146, +0.728] |
| FusionBench (n=8), Ridge, mixed_uniform | BiCaR-Shared | +0.299 | 8/8 | 0.0078 | [+0.180, +0.437] |
| FusionBench (n=8), Ridge, mixed_uniform | BiCaR-Hier | +0.276 | 7/8 | 0.0156 | [+0.125, +0.464] |
| FusionBench (n=8), Ridge, mixed_uniform | BiCaR-Hier-Clip | +0.276 | 7/8 | 0.0156 | [+0.125, +0.464] |
| FusionBench (n=8), HistGBR, Pooled | EWMA-PM | +0.157 | 3/8 | 0.9453 | [-0.213, +0.728] |
| FusionBench (n=8), HistGBR, Pooled | BiCaR-Shared | +0.006 | 5/8 | 0.6406 | [-0.067, +0.066] |
| FusionBench (n=8), HistGBR, Pooled | BiCaR-Hier | +0.112 | 5/8 | 1.0000 | [-0.061, +0.404] |
| FusionBench (n=8), HistGBR, Pooled | BiCaR-Hier-Clip | +0.112 | 5/8 | 1.0000 | [-0.061, +0.404] |
| FusionBench (n=8), HistGBR, mixed_uniform | EWMA-PM | +0.098 | 3/8 | 0.7422 | [-0.166, +0.483] |
| FusionBench (n=8), HistGBR, mixed_uniform | BiCaR-Shared | -0.027 | 4/8 | 0.5781 | [-0.083, +0.021] |
| FusionBench (n=8), HistGBR, mixed_uniform | BiCaR-Hier | +0.058 | 4/8 | 0.8438 | [-0.083, +0.256] |
| FusionBench (n=8), HistGBR, mixed_uniform | BiCaR-Hier-Clip | +0.058 | 4/8 | 0.8438 | [-0.083, +0.256] |

## Table 8 — Rich Price Drift & Real SPROUT Token-Table Counterfactuals

| Method | SPROUT Token-Table All Q | Post-Shock Q | Mean $B/b$ | Post-Warmup MAE | S2B Drift ($n=15$) $\Delta Q_{\text{post}}$ (pp, Wins, $p$) |
|---|---:|---:|---:|---:|---|
| PD-Base | 0.8367 | 0.8324 | 0.9990 | -- | ref |
| RunningAvg-PM | 0.8413 | 0.8374 | 1.0002 | 0.5000 | +0.62 pp (13/15, p=0.0003) |
| EWMA-PM | 0.8416 | 0.8383 | 1.0003 | 0.4352 | +0.78 pp (14/15, p=0.0001) |
| Receipt-Scalar | 0.8404 | 0.8378 | 0.9958 | 0.4418 | -- |
| Receipt-IO | 0.8405 | 0.8379 | 0.9955 | 0.4429 | -- |
| BiCaR-Shared | 0.8378 | 0.8314 | 1.0009 | 0.6023 | +0.11 pp (9/15, p=0.4263) |
| BiCaR-Hier | 0.8409 | 0.8371 | 1.0029 | 0.4770 | +0.60 pp (15/15, p=0.0001) |
| BiCaR-Hier-Clip | 0.8411 | 0.8375 | 1.0024 | 0.4768 | +0.59 pp (15/15, p=0.0001) |
| TrueC-PD | 0.8528 | 0.8495 | 0.9924 | -- | +1.45 pp (15/15, p=0.0001) |

## Table 9 — Blind FusionBench Shocks, Clean Holdouts & Contextual AutoBench

| Method | FB Shocks ($n=12$) $\Delta Q_{\text{post}}$ (pp, Wins, $p$) | Holdouts Ridge ($n=10$) $\Delta Q$ | Holdouts HistGBR ($n=10$) $\Delta Q$ | AutoBench Ridge Post-Q (Ridge / HGB Max $B/b$) |
|---|---|---|---|---|
| PD-Base | ref | ref | ref | 0.9355 (1.531 / 1.210) |
| RunningAvg-PM | +0.29 pp (9/12, p=0.0522) | +0.04 pp (5/10, p=0.9219) | -0.01 pp (6/10, p=1.0000) | 0.9355 (1.391 / 1.301) |
| EWMA-PM | +0.24 pp (9/12, p=0.0771) | +0.04 pp (5/10, p=0.8457) | +0.11 pp (6/10, p=0.4922) | 0.9353 (1.282 / 1.623) |
| Receipt-Scalar | +0.31 pp (7/12, p=0.0840) | -- | -- | -- |
| Receipt-IO | +0.22 pp (6/12, p=0.1934) | -- | -- | -- |
| BiCaR-Shared | +0.16 pp (11/12, p=0.0161) | +0.32 pp (8/10, p=0.0137) | +0.17 pp (7/10, p=0.2754) | 0.9343 (1.534 / 1.620) |
| BiCaR-Hier | +0.20 pp (7/12, p=0.0830) | +0.37 pp (7/10, p=0.1055) | +0.23 pp (7/10, p=0.1602) | 0.9348 (1.532 / 1.686) |
| BiCaR-Hier-Clip | +0.20 pp (7/12, p=0.0830) | +0.37 pp (7/10, p=0.1055) | +0.23 pp (7/10, p=0.1602) | 0.9347 (1.532 / 1.686) |
| TrueC-PD | +0.66 pp (11/12, p=0.0010) | +1.30 pp (10/10, p=0.0020) | +1.18 pp (9/10, p=0.0039) | 0.9318 (1.022 / 1.023) |

## Table 10 — Matched-Spend Pareto & End-to-End CPU Latency Breakdown

### Part A: Matched-Realized-Spend Pareto Quality Gain (7 Budgets)
| Scenario | BiCaR-Hier-Clip vs PD-Base (pp) | EWMA-PM vs PD-Base (pp) | BiCaR-Hier-Clip vs EWMA-PM (pp) |
|---|---:|---:|---:|
| FB_5x_deepseekr1 | +0.343 | +0.166 | +0.176 |
| FB_MBPP_mixed | +1.087 | +1.176 | -0.089 |
| RB_MBPP_mixed | +1.936 | +0.079 | +1.857 |
| SP_5x_gpt4omini | +1.173 | +1.243 | -0.070 |

### Part B: Single-Query CPU Overhead (Apple M1, 1 thread)
| Component | CPU Time (ms/query) | Relative to Ridge Front-End |
|---|---:|---:|
| PromptFeaturizer (TF-IDF+SVD+meta) | 1.53850 | 0.9433x |
| Ridge Ex-Ante Predictors (Q & C) | 0.09250 | 0.0567x |
| HistGBR Ex-Ante Predictors (Q & C) | 18.19730 | 11.1571x |
| PD-Base Online Step | 0.02195 | 0.0135x |
| EWMA-PM Online Step | 0.04451 | 0.0273x |
| BiCaR-Shared Online Step | 0.06302 | 0.0386x |
| BiCaR-Hier Online Step | 0.07455 | 0.0457x |
| BiCaR-Hier-Clip Online Step | 0.10162 | 0.0623x |
| **End-to-End: Ridge + EWMA-PM** | **1.67551** | **1.0273x** |
| **End-to-End: Ridge + BiCaR-Shared** | **1.69402** | **1.0386x** |
| **End-to-End: Ridge + BiCaR-Hier-Clip** | **1.73262** | **1.0623x** |
| **End-to-End: HistGBR + BiCaR-Hier-Clip** | **19.83742** | **12.1627x** |