**Q1. Why is the routing rule argmax(q̂ − λĉ)?**
It is the per-query best response of the Lagrangian of the budgeted LP: the single budget constraint gets multiplier λ, the problem separates by query, and a linear objective over a simplex is maximised at a vertex (§B1). λ is the price of budget: λ* = ∂OPT/∂b.

**Q2. Why λ ≥ 0?**
It multiplies an inequality constraint "cost ≤ b". A negative price would mean the budget is worthless, which can only happen when the budget does not bind; then λ*=0.

**Q3. What are the KKT conditions, in one sentence each?**
(1) Each chosen arm maximises q − λ*c; (2) spend ≤ b; (3) λ*(b − spend) = 0.

**Q4. Derive the pacer update from gradient descent.**
∂g/∂λ = b − c̄(λ) (Danskin). Replace c̄ by the realised bill c_t. Gradient descent on the convex dual gives λ ← λ + η′(c_t − b). Normalising with u = λb gives u ← u + η(c_t − b)/b, so η′ = η/b^2 (§B2).

**Q5. Why does the update divide by b^2?**
So that η is dimensionless and means the same relative step on benchmarks with very different cost scales (§B2).

**Q6. When does the pacer oscillate?**
Linearised, e_{t+1} = (1 − G)e_t with loop gain G = ηk, where k = |d(c̄/b)/du|. Oscillation starts at G > 1 and instability at G > 2. On the real validation folds the median G is 0.10, 0.42, 1.67 and 5.2 for η = 0.005, 0.02, 0.08 and 0.25 (`real_checks/pacer_gain.csv`).

**Q7. Why is λ capped at 100/b?**
It is arbitrary (A1). Since u* ≈ 0.016–0.057 on the validation folds, the cap is about 2,500× the operating price. The sweep shows λ_max/b ∈ [3, 10^4] gives identical results.

**Q8. Why log-residuals?**
Cost shifts are multiplicative, and bills span orders of magnitude. Logs turn multipliers into additive offsets that a linear model learns, and exp(·) keeps costs positive (§B3).

**Q9. What is the Jensen bias of log calibration?**
The estimator learns E[log ratio], but spend depends on E[ratio] ≥ exp(E[log ratio]). The factor is e^{σ^2/2} for lognormal residuals: about 1.17 on SPROUT validation and 1.02 on RouterBench ID (`real_checks/jensen.csv`). Because it is roughly common to all arms, Observation 1 says the pacer absorbs it by raising λ.

**Q10. Why clip the residual at ±3 and the correction at [−2.2, 2.5]?**
Robustness (a single bill can be 300× off) and a finite B_y for Prop 4. Provenance: decision D06, after a pilot with 4.0 and ±3.5. The sweeps show both are *flat* on the mixed grid; clip_y=1 is marginally better.

**Q11. Derive EWMA-PM as weighted least squares.**
θ = argmin Σγ^{n−s}(y_s − θ)^2 + μθ^2 gives θ = S/(N + μ) with S = Σγ^{n−s}y_s (§B4).

**Q12. What is the memory of an EWMA?**
1/(1 − γ) visits; half-life ln 0.5/ln γ. For γ = 0.95: 20 visits, half-life 13.5. For γ = 0.992: 125.

**Q13. How does the bias–variance trade-off of γ work?**
Variance ≈ σ^2(1 − γ)/(1 + γ) falls as γ → 1. Lag under drift ≈ δγ/(1 − γ) rises. The optimum has 1 − γ ∝ (δ/σ)^{2/3}.

**Q14. What fraction of a step shift does the anchored estimator ever learn?**
θ∞/Δ = 1/(1 + μ(1 − γ)): 90.9% for EWMA-PM (0.95, 2), 81.6% for the BiCaR per-model block (0.985, 15), 80.6% for the shared block (0.992, 30). This permanent shrinkage is the price of stability.

**Q15. Why is λ_min(A + μI) ≥ μ?**
vᵀAv = Σγ^{t−s}(ψ_sᵀv)^2 ≥ 0 for every unit v, so adding μI gives at least μ. Dormant directions keep eigenvalue exactly μ, so their weight stays 0 (§B5).

**Q16. What is RLS wind-up?**
In forgetting-factor RLS, P_t = (γ^t P_0^{−1} + A_t)^{−1}. Along a dormant direction P = P_0γ^{−t} grows exponentially. Simulation: 3.1×10^1^2 at t = 3000 (γ = 0.99), exactly the formula (`synthetic/prop4_gram_vs_rls.csv`).

**Q17. What is the hierarchical decomposition for?**
To share query-driven shifts across all arms (fast, M× the data) while keeping model-specific shifts separate. Its cost: both blocks have intercepts, so a single-arm shock leaks into the shared intercept: w_sh* = (75/173)p₁Δ (§B6).

**Q18. Verify the leakage constant.**
Simulation with the code constants: 0.068/0.209/0.346/0.557 vs formula 0.070/0.209/0.349/0.558 for p₁ = 0.1/0.3/0.5/0.8 (`synthetic/gauss_seidel_leakage.csv`).

**Q19. Explain Observation 1.**
If c = κĉ for all arms and queries, then q − κλ*ĉ = q − λ*c, so the argmax is identical. A scalar price absorbs a uniform shift (synthetic check: KKT gap 0.005 pp for κ up to 5).

**Q20. Is Observation 1 exact in finite time?**
No. The pacer must move u from u* to κu*.

**Q21. Explain Theorem 1 intuitively.**
If some queries need a low price (their good upgrade is under-predicted) and others need a high price (their upgrade is over-predicted), one scalar λ cannot satisfy both. Every λ mis-routes one of the sets.

**Q22. Where is Theorem 1's scope limited?**
Part 2 assumes λ_t ⊥ x_t (i.i.d. stream). In bursts λ_t can track the slice: with η = 0.1 the gap falls from 4.2 pp (L = 1) to 1.0 pp (L = 2000), but with η = 0.005 it does not (`synthetic/thm1_runlength.csv`).

**Q23. State Prop 2.**
Under OOD cost under-prediction, the mixed-stream price rises above the ID price, so ID queries are starved: L ≥ λ_ID*(π/(1 − π))(c̄_OOD(λ_mix) − b). Mirror case ρ < 1: OOD starvation.

**Q24. Why is the bound tight?**
It uses only budget accounting and revealed preference, no minimal gap δ_min. Simulation: in all 9 rows with ρ_OOD > 1, simulated loss ≥ bound (e.g. 7.91 ≥ 6.44 pp).

**Q25. Explain Prop 3.**
Q*(b) is concave (mixtures of policies are feasible). A fluctuating spend B_t therefore gives E Q*(B_t) ≤ Q*(E B_t), a loss ≥ (μ_Q/2)Var(B_t). Simulation: Jensen loss 0.005 → 11.2 pp as η goes 0.001 → 1 (`synthetic/prop3_jensen.csv`).

**Q26. State Prop 5.**
The bill is revealed after the decision, so if it can exceed the remaining budget, no pre-call mask guarantees Σc ≤ B almost surely.

**Q27. Markov vs Cantelli vs empirical quantile.**
Markov 1/k and Cantelli 1/(1 + k^2) hold for all distributions but are loose (lognormal: 5.5% vs 33%). Empirical validation quantiles are accurate on ID (q95 → 0.95) but not under OOD shift (q95 → 0.78 median; on MBPP OOD a q99 guard covers 0.1%) (§B7).

**Q28. Is the ex-ante cap a hard cap?**
No. Overrun share of streams: 20.8% at q95, 10–12.5% at q99, 0–0.8% at the validation max. Quality is unchanged (71.8–72.0%) (`summary/ex_ante_cap_quantile_sweep.md`).

**Q29. What is the "85th quantile"?**
There is none. "omega85" is the notebook version name "Omega 8.5". The quantile levels in the code are 99 (TrainP99), 95/99/max (ex-ante cap) and 90/95 (OOD score).

**Q30. What is the "0.08"?**
The HistGradientBoosting learning rate (`src/models/predictors.py:70`), and ADP-HT α = σ = 0.08 in the omega85 notebook. The main pacer η is 0.02 (EMA pacer 0.05; X4v2 tuned over 0.001–0.05).
