# Chapter: Why things fail

| # | Failure mechanism | Root cause (formula) | Evidence | Mitigation in code | Residual risk |
|---|---|---|---|---|---|
| 1 | Price too noisy / oscillating (large η) | Loop gain G = ηk > 1; Prop 3 Jensen loss ≥ (μ_Q/2)Var(B_t) | Median G = 1.67 at η = 0.08, 5.2 at 0.25; quality −2.9 pp at 0.08, −7.2 pp at 0.25 vs 0.02 | η = 0.02 (T-dev) | η = 0.02 is not optimal; 0.002 is +1.06 pp |
| 2 | Slow response (tiny η) | Time constant 1/G steps | Median settling ≈ 1/G: 9.6 steps at η = 0.005 vs 2.4 at 0.02 (`summary/pacer_gain.md`) | validated λ₀ | late shifts |
| 3 | Heterogeneous cost shift | Theorem 1: one scalar λ cannot satisfy two regimes | Synthetic gaps 1.8–13.6 pp; calibrated ≤ 0.013 pp | BiCaR calibration | calibration is censored to chosen arms |
| 4 | Censoring of unchosen arms | Only y of the chosen arm is observed | Mechanism only; no dedicated experiment was run | none (label-free by design) | a cheaper unchosen arm stays invisible |
| 5 | Gauss–Seidel leakage | w_sh* = (75/173)p₁Δ | Simulation matches within 3% | EWMA-PM baseline is better on tariff shocks | — |
| 6 | Ridge shrinkage of the learned shift | θ∞/Δ = 1/(1 + μ(1 − γ)) | 80.6–90.9% of a step is learned | — | 5× shock learned as ≤ 3.7–4.3× by one block |
| 7 | RLS wind-up | P = P₀γ^{−t} on dormant directions | Simulation: dormant-direction P = 3.1×10^12 at t = 3000 (γ = 0.99), matching the formula (`synthetic/prop4_gram_vs_rls.csv`) | ridge anchor, output clip | — |
| 8 | Heavy-tailed bills | Prop 5: bill revealed post-decision | Mask overrun 4.7–14.8% (synthetic Pareto); real ex-ante cap 0.8–21% | reserve guard, ex-ante cap | soft, not hard |
| 9 | Quantile guard under shift | Validation exchangeability fails OOD | q95: ID 0.95, OOD 0.78 median; MBPP OOD q99 0.001 | — | guarantees are ID-only |
| 10 | Weak quality predictor | argmax uses q̂; errors in q̂ change the ranking | 10-fold predictor benchmark: TF-IDF Ridge top-1 83.2% ID / 77.6% OOD vs Emb MLP 78.0% / 71.3%; Emb MLP routing −4.04 pp stationary / −4.46 pp tariff shift vs TF-IDF Ridge (`results/embeddings_check/`) | — | — |
| 11 | Outlier domain (kandk) | Bimodal quality ladder + heterogeneous tariff | +33.4 pp kandk; −0.28 without | report median / jackknife | headline means are unstable |
| 12 | Pseudo-replication | Streams within a domain are dependent | ICC₁ = 0.146–0.239, design effect 5.0–15.6 (`viva/viva_question_bank.md`) | cluster-level tests | — |

