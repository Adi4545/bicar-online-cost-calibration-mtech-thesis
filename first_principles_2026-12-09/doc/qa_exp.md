**Q55. Which constant is the most fragile, and what is the evidence?**
η. Over η ∈ [0.001, 0.5] BiCaR-Hier quality spans 11.2 pp, and the frozen 0.02 is 1.06 pp below the best (0.002). All other core constants move quality by ≤ 0.24 pp over wide ranges (`summary/sweep_classification.md`).

**Q56. Is η = 0.02 near-optimal for the BiCaR *gain*?**
The relative gain Hier−PD is +0.15 to +0.24 pp for η ≤ 0.02 and negative from 0.05. But by domain the sign flips: MBPP +2.10 pp at η = 0.001 vs −0.25 at 0.02; MMLU-Pro −0.19 vs +0.69.

**Q57. Why does quality fall when η grows, although overspend is rare?**
Mean BR falls from 0.999 to 0.936 as η goes 0.001 → 0.5 (under-spending), and the Jensen loss of Prop 3 grows with the variance of spend. Prop 3 simulation: 0.005 → 11.2 pp.

**Q58. Does the per-model block help on the mixed-domain grid?**
No measurable help: increasing μ_m to 10^4 (switching it off) *raises* quality by 0.06 pp.

**Q59. Are the clip bounds important?**
On the mixed grid, no: clip_corr wider than ±2.2 gives identical results, and clip_y=1 is +0.03 pp vs 3. Under heavy tails they matter.

**Q60. Does removing the ridge anchor break bounded Gram?**
Yes in the sense of Prop 4: the anchor guarantees λ_min ≥ μ. Without it (μ = 10^-^6) the weights can grow along weakly excited directions.

**Q61. How does censoring on unchosen arms appear?**
A price cut on an arm the router never picks is never observed, so the label-free calibrator cannot learn it; only the leaky TrueC oracle, which sees every arm's bill, can.

**Q64. Large-η oscillation vs tiny-η slow response after a step?**
The linearised pacer has loop gain G (`summary/pacer_gain.md`, median over folds): G = 0.10 at η = 0.005, 0.42 at 0.02, 1.67 at 0.08 and 5.2 at 0.25. The settling time is about 1/G steps: 9.6 steps at η = 0.005 vs 2.4 at 0.02. Above G = 1 the response oscillates (`synthetic/pacer_linear_response.csv`), and the η sweep shows quality −2.9 pp at 0.08 and −7.2 pp at 0.25 vs 0.02.

**Q65. Weak vs strong quality predictor?**
In the 10-fold ML / DL / embedding benchmark (`results/embeddings_check/`), TF-IDF Ridge has the best top-1 arm hit (83.2% ID, 77.6% OOD) and the best BiCaR-Hier routing quality (73.38% stationary, 77.25% tariff shift). TF-IDF MLP has a slightly lower quality MAE (0.2959 ID, 0.4041 OOD) but a lower top-1 hit (81.4% ID, 75.6% OOD) and lower routing (−1.32 pp stationary, −1.53 pp tariff shift, BiCaR-Hier). Emb MLP is worst (78.0% / 71.3% top-1; −4.04 pp / −4.46 pp routing). Because quality labels never arrive online, a weak arm ranking cannot be repaired by billing calibration.

**Q66. Heavy-tailed costs?**
Prop 5: no ex-ante mask is a hard cap. Synthetic Pareto bills give mask overruns of 4.7–14.8% (`synthetic/prop5_overrun.csv`). On real folds the ex-ante cap overruns in 21% of streams at q95 and 0–0.8% at the validation max (`summary/ex_ante_cap_quantile_sweep.md`).

**Q67. The kandk outlier?**
+33.4 pp on LODO tariff, but the median is −0.11 and the mean without kandk is −0.28. kandk has a bimodal quality ladder (best − median 0.566 vs 0.129 elsewhere) and the tariff construction multiplies efficient arms ×4 and expensive ones ×0.25, a heterogeneous shift. Its uncalibrated BR is 1.84 with 100% of streams over 1.05 (§kandk).

**Q69. Do the theorems hold in simulation?**
Prop 1 (dual = LP, 5 decimals); Obs 1 (gap 0.005 pp at all κ); Thm 1 (heterogeneous gaps 1.8–13.6 pp, calibrated ≤ 0.013 pp); Prop 2 (bound ≤ truth in 9/9); Prop 3 (loss monotone in Var); Prop 4 (RLS wind-up exact); Prop 5 (mask overruns 4.7–14.8%); leakage constant within 3%.

**Q70. Which design choices have no recorded justification?**
β = 0.10, resolve_every 5, warm-up 20, λ_max 100/b, reserve 0.5, slack 1.15, pathwise exponent 1.5, EWMA γ 0.95 / μ 2, SVD ctx 8, Ridge α 10, T 1500, π 0.40, budget fractions, overrun 1.05, and the 20% MAE warm-up (Part A).

**Q71. Which are tuned on development data?**
η (0.25 → 0.02 after the Stage-F pilot overshoot), the D06 tuple (γ_sh, γ_m, μ_sh, μ_m, clips, svd 48, max_features 10000), and pm_cols = (3,) (added while looking at Chinese-Eval). The X4v2 η grid is the only validation-tuned rule.

