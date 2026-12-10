# Failure mode: the `kandk` outlier (X4v2 held-out benchmark families)

**Source.** The committed X4v2 curves (`PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/x4_v2_curves.csv`) were re-analysed with the repaired matched-spend statistic (`stats_repaired.common_interval_multi_contrast`). The contrast is ExtraTrees|ValTuned|EWMA-PM minus ExtraTrees|ValTuned|None. Nothing was re-run. Outputs are in `results/kandk/`.

![kandk](../figures/kandk.png)

| Regime | Domains | Mean | Median | 10%-trimmed | Without kandk | kandk | Jackknife range | Wins |
|---|---|---|---|---|---|---|---|---|
| ID_Stationary | 14 | -0.07 | +0.00 | +0.05 | +0.15 | -2.87 | [-0.18, +0.15] | 7/14 |
| ID_TariffShift | 14 | +2.44 | +0.84 | +1.47 | +1.37 | +16.44 | [+1.37, +2.62] | 14/14 |
| LODO_Stationary | 14 | +0.06 | +0.07 | +0.08 | -0.02 | +1.07 | [-0.02, +0.16] | 8/14 |
| LODO_TariffShift | 14 | +2.13 | -0.11 | +0.23 | -0.28 | +33.41 | [-0.28, +2.78] | 6/14 |

(Matched-spend quality difference EWMA-PM − uncalibrated, pp, domain-level means over 3 seeds × budgets; `results/kandk/kandk_summary.csv`.)

**What is special about kandk.**
1. **A bimodal quality ladder.** On the LLMRouterBench fresh data, the 11 models on kandk form two groups: 6 models at 9.7–22.9% accuracy and 5 models at 50.9–79.4%. So the best-model minus median-model gap is 0.566, against a median of 0.129 over the other LLMRouterBench domains. Getting the arm ranking right is worth tens of pp, not fractions.
2. **The tariff construction is heterogeneous by design.** `select_train_only_shock` (`fresh_exp_common.py:211-235`) multiplies the 2 *most cost-efficient* arms ×4 and the 2 *most expensive* remaining arms ×0.25. This changes the cost ordering of arms, exactly the case of Theorem 1, and it breaks Prop 2's cost-order-preservation assumption.
3. **The uncalibrated pacer then overspends on kandk LODO-Tariff.** Its budget ratio is 1.84, and 100% of its streams exceed 1.05. EWMA-PM brings it down to 1.02–1.25. Most of the +33 pp is therefore a *spend* effect corrected by matched-spend interpolation only partly, plus the huge quality ladder.

**Arithmetic sensitivity.**

| Regime | Mean | Median | 10%-trimmed | Without kandk | Jackknife range |
|---|---|---|---|---|---|
| LODO tariff | +2.13 | −0.11 | +0.23 | −0.28 | [−0.28, +2.78] |
| ID tariff | +2.44 | +0.84 | +1.47 | +1.37 | [+1.37, +2.62] |

The LODO tariff "gain" is one domain; the ID tariff gain survives removing kandk.

**Examiner answer.** "Report the prespecified mean with kandk, and disclose the median and the without-kandk mean. Do not claim a general LODO-tariff benefit. Explain kandk by its quality ladder plus the heterogeneous tariff design, which is exactly Theorem 1's regime: calibration is valuable there precisely because a single price cannot correct an arm-dependent cost change."
