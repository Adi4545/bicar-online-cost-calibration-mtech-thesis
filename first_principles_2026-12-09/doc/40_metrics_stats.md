# Part B (cont.) — Every metric and every statistical test

## Metrics

**Quality.** $\bar Q=\frac1T\sum_tq_{t,m_t}$: the mean realised correctness or score of the chosen model (accuracy on 0/1 labels). It is the objective of the LP, so it is the natural primary metric. It is reported in pp (×100).

**Budget ratio (BR).** $\mathrm{BR}=\frac{1}{Tb}\sum_tc_{t,m_t}$. BR=1 spends exactly the budget.
- *Why:* quality is meaningless without spend, since any router can buy quality with money.
- *Misses:* *when* money was spent (the time path) and the tail risk.

**Overrun indicator (BR>1.05).** The fraction of streams more than 5% over budget. The 5% threshold has no recorded justification. It is a tolerance for the inevitable last-steps noise. Under a 0.5-step reserve the expected overshoot is below one bill (about $1/T\approx0.07\%$ of $B$), so 5% flags genuine pacing failure, not noise.

**Matched-spend interpolation** (`stats_repaired.common_interval_multi_contrast`). Each policy gives points (realised mean cost, quality) at several budgets. Then:
1. Build the *monotone frontier*: sort by cost and take the running maximum of quality. This is the free-disposal hull, since a richer policy could always behave like the poorer one.
2. Take the common realised-cost interval $[\max_k\min c_k,\ \min_k\max c_k]$.
3. Interpolate each frontier linearly on 201 grid points and average.

The difference of the averages is $\frac1{hi-lo}\int_{lo}^{hi}(Q_A(c)-Q_B(c))\,dc$, the *area between frontiers* per dollar.
- *Why:* two pacers rarely spend exactly the same amount. Comparing raw quality rewards the one that overspends.
- *Misses / overlap rules:* a cell with no overlap is excluded ("unsupported"), and the excluded count is reported. Linear interpolation between only 3–7 budgets under-estimates a concave frontier. The cumulative maximum can hide non-monotonicity.

**Log-cost MAE.** $\frac{1}{T-T/5}\sum_{t>T/5}|\log c_t-\log\hat c^{\text{eff}}_{t,m_t}|$: the error of the cost forecast on the arms actually chosen, after a 20% warm-up (`bicar.py:289-290`).
- *Why log:* errors are multiplicative.
- *Misses:* selection bias (it is measured only on the chosen arms) and the 20% warm-up choice, which has no recorded justification.

**AUROC (OOD detector, `metrics.auroc_ood`).** $P(s_{OOD}>s_{ID})$, the Mann–Whitney statistic divided by $n_1n_0$. It is threshold-free. It does *not* say how much routing improves.

**Pareto (frontier) gap.** The matched-spend difference between a policy and the clairvoyant LP oracle on the common interval. It is "how much is left on the table". The LP knows true $q$ and $c$, so this is an upper bound, not an achievable target.

## Statistical tests

**Unit of inference.** Streams from the same LODO domain share the fold, the predictors and the pool of queries. They are **not independent**. The independent unit is the domain cluster (10 here; 14 in X4v2). Families are the benchmarks (SPROUT and RouterBench).

**Design effect.** $\mathrm{DE}=1+(m-1)\rho_{ICC}$, where $m$ is the number of streams per cluster and $\rho_{ICC}$ the intra-cluster correlation of the paired difference. The effective $n$ is $N/\mathrm{DE}$. In the repository's clustered analysis (`viva/viva_question_bank.md`), ICC₁ = 0.146–0.239 and the design effect is 5.0–15.6, so stream-level p-values treat correlated streams as independent. This is pseudo-replication.

**Wilcoxon signed-rank (exact).** Rank the $|d_i|$ and sum the ranks of positive $d_i$. Under $H_0$ (symmetry about 0) each sign is a fair coin, so all $2^n$ sign patterns are equally likely.
- **p-value floor:** the most extreme pattern (all positive) has probability $2^{-n}$, so the minimum two-sided p is $2\cdot2^{-n}=2^{1-n}$.

| Clusters $n$ | Minimum two-sided p |
|---|---|
| 5 | 0.0625 |
| 10 | 0.00195 |
| 14 | 0.000122 |

**Consequence:** a family of 5 domains can *never* reach p<0.05 with an exact two-sided Wilcoxon, whatever the effect size. Per-family "non-significance" with 5 domains carries no information.

**Sign test.** Count the wins and apply Binomial(n, ½). It is robust but low-powered.

**Paired cluster bootstrap.** Resample the clusters with replacement $B=2000$ times and take the 2.5/97.5 percentiles of the mean.
- *Misses:* with $n=10$ the percentile interval under-covers (it is too narrow by roughly a factor $\sqrt{(n-1)/n}$ and ignores skew).
- The Monte-Carlo error of an endpoint scales as $1/\sqrt B$. The seeds 42 / 20261127 have no meaning beyond reproducibility.

**Holm–Bonferroni.** Sort the $m$ p-values ascending and reject $p_{(i)}$ while $p_{(i)}\le\alpha/(m-i+1)$. Equivalently, the adjusted $p_{(i)}=\max_{j\le i}\min(1,(m-j+1)p_{(j)})$. It controls the family-wise error under any dependence and is uniformly more powerful than Bonferroni.
- **Families in the repo** (`rescue/analyze_rescue_results.py:238-266`): P1/P1b (prospective FB, mixed or pooled: 2 backbones × {EWMA-PM, Shared, Hier-Clip} vs PD), H2H complexity gate (6 Hier-Clip vs EWMA contrasts), R1/R1b (retrospective Suite 1), and M (MAE mechanism, 8 contrasts).
- The *choice of family* changes the adjusted p. It must be fixed before looking.

**TOST equivalence.** Use two one-sided t-tests, $H_{01}:\mu\le-\delta$ and $H_{02}:\mu\ge\delta$, with $p=\max(p_1,p_2)$; equivalence is declared at p<0.05. That is the same as the 90% CI lying inside $(-\delta,\delta)$.
- **Margins:** the primary ±0.25 pp is about 1/3 of the 0.88 pp retrospective gain (`prereg_v2_amendment`). The sensitivities are ±0.20/±0.30, where ±0.30 was introduced post hoc and equals the 0.29 pp MDE.
- *Misses:* the margin is a value judgement, and with n=10–14 clusters the TOST has little power. In the review-fix re-analysis (`review_fixes_2026-12-09/doc_fragments/short_corrections.md`), the X4v2 stationary EWMA-PM − None TOST is inconclusive: p = 0.101 (±0.25 pp) held-out and p = 0.260 (±0.25 pp) in-distribution.

**Cluster inference vs stream inference.** All primary claims should use the cluster level. Leave-one-family-out (LOFO) shows dependence on one benchmark.
