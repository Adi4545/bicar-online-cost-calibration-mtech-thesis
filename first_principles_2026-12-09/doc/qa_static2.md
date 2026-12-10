**Q31. Why matched-spend comparison?**
Policies at the same nominal budget realise different spends. Raw quality rewards overspending. The statistic integrates both monotone frontiers over their common realised-spend interval (§B, metrics).

**Q32. What is lost by the monotone (free-disposal) frontier?**
If a policy is non-monotone (more spend, less quality), the cumulative maximum hides it and can favour that policy.

**Q33. What happens if frontiers don't overlap?**
The cell is "unsupported" and excluded; the count is reported. Excluding many cells changes which domains are represented.

**Q34. Why is the log-cost MAE in log space and after T/5?**
Multiplicative errors; the warm-up removes the learning transient. T/5 has no recorded justification.

**Q35. What does AUROC measure here?**
The probability that an OOD prompt gets a higher OOD score than an ID prompt. It ignores calibration of the threshold and routing value.

**Q36. What is the Pareto gap?**
The matched-spend gap to the clairvoyant LP that knows true q and c. It is an upper bound on what any router could achieve, not a reachable target.

**Q37. Why analyse at the domain level, not the stream level?**
Streams from one LODO domain share the fold, predictors and query pool, so they are dependent. Stream-level p-values treat them as independent (pseudo-replication).

**Q38. What is the design effect?**
DE = 1 + (m − 1)ρ_ICC; n_eff = N/DE.

**Q39. Why can't a 5-domain family be significant?**
The exact two-sided Wilcoxon minimum p is 2^{1−n}: 0.0625 at n = 5, 0.00195 at n = 10.

**Q40. How many bootstrap draws?**
2000 in the code. The B-sweep shows the Monte-Carlo sd of the CI endpoints is small vs the sampling width.

**Q41. Explain Holm.**
Order p-values; compare p_(i) with α/(m − i + 1); stop at the first failure. It controls the family-wise error under any dependence.

**Q42. Which Holm families exist?**
P1, P1b, H2H, R1, R1b, M (`rescue/analyze_rescue_results.py:238-266`). The family must be fixed in advance.

**Q43. Explain TOST and the margins.**
Two one-sided tests for |μ| < δ, equivalent to a 90% CI inside (−δ, δ). Primary ±0.25 pp (≈⅓ of the 0.88 pp retrospective gain); ±0.20/±0.30 sensitivity.

**Q44. Why is λ₀ calibrated on validation?**
To start near u*, making the distance D in the OGD bound small. Sweep: 0×–4× λ₀ changes quality by ≤0.03 pp at T = 1500; 10× under-spends (BR 0.981).

**Q45. Why resolve every 5 steps?**
Compute. Staleness ≤ 4 observations out of a 125-query memory (≈3%). Sweep range 0.06 pp: flat.

**Q46. Why pm_cols = (3,) (non-ASCII ratio)?**
It was added while evaluating Chinese-Eval (c2 report row b): a domain-informed bias.

**Q47. Why the ridge α = 10 in the predictors (default 3)?**
No recorded justification.

**Q48. Why SVD 48 and ctx 8?**
Pilot used 32; D06 changed to 48 without a recorded comparison.

**Q49. Why T = 1500 and π_OOD = 0.40?**
No recorded justification.

**Q50. Why budget fractions 0.10/0.20/0.35?**
No recorded justification; they span low to mid budget.

**Q51. What does the hard-cap reserve 0.5 do?**
Forces the cheapest arm when the remaining budget is below the cheapest-arm prior mean for the remaining steps plus half a step. It is a soft guard (Prop 5).

**Q52. What does the affordability slack 1.15 do?**
Lets the current query spend 15% more than the excess over the reserve. No recorded justification.

**Q53. What is the pathwise exponent 1.5?**
λ_eff = λ(b/b_rem)^1.5. No recorded justification.

**Q54. What is the EMA β = 0.10?**
Memory 10 steps; it smooths the gradient and adds lag.
