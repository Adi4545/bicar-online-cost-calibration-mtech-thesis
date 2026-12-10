# Part B (cont.) — The theory results with full proofs and simulation checks

The statements follow thesis Ch. 3 (`thesis/mtech_thesis.md` §3.2–3.7). The proofs are rewritten here step by step. Each result is checked against a synthetic instance with known ground truth (`scripts/exp_E_synthetic.py`, about 90 s): 4,000 queries, 3 ordered arms, and logistic quality in log-cost.

## Proposition 1 (exact dual of the offline LP)

**Statement.** For $b\ge c_{\min}$: $\mathrm{OPT}(b)=\min_{\lambda\ge0}g(\lambda)$ with $g(\lambda)=\lambda b+\frac1T\sum_t\max_m(q_{t,m}-\lambda c_{t,m})$. Some optimal solution is integral on at least $T-1$ queries.

**Proof.**
1. *Weak duality.* For any feasible $p$ and any $\lambda\ge0$: $\frac1T\sum p\cdot q\le\frac1T\sum p\cdot q+\lambda(b-\frac1T\sum p\cdot c)=\mathcal L(p,\lambda)\le g(\lambda)$.
2. *Strong duality.* This is a feasible, bounded LP, so LP duality holds. $g$ is the LP dual after eliminating the per-query simplex multipliers.
3. *Integrality.* A basic optimal solution of an LP with $T$ simplex constraints plus one budget row has at most $T+1$ nonzero variables. Each of the $T$ blocks needs at least one, so at most one block is split. That split costs at most $\max(q)-\min(q)\le1$ out of $T$, an $O(1/T)$ gap. ∎

**Check.** The LP value equals $\min g$ to 5 decimals. The best deterministic scalar policy is within 0.001–0.005 pp of the LP, below $1/T=0.025$ pp (`prop1_duality.csv`).

## Observation 1 (uniform shifts are absorbed by the price)

**Statement.** If $c_m(x)=\kappa\hat c_m(x)$ for all $m,x$, then $\arg\max(q-\kappa\lambda^*\hat c)=\arg\max(q-\lambda^*c)$, and the uncalibrated dual satisfies $\tilde g(\kappa\lambda)=g(\lambda)$. A budget-clearing scalar pacer has zero asymptotic KKT gap.

**Proof.** $q_m-(\kappa\lambda^*)\hat c_m=q_m-\lambda^*(\kappa\hat c_m)=q_m-\lambda^*c_m$ for every $m$, so the argmax sets are identical. The map $\lambda\mapsto\kappa\lambda$ is a bijection of $[0,\infty)$, so the minimiser moves to $\kappa\lambda^*$. The feedback $c_t-b=\kappa(\hat c_t-b/\kappa)$ is a positive multiple of a sub-gradient of $\tilde g$, so the pacer's fixed point is $\kappa\lambda^*$. ∎

**Caveats the thesis states only partly.**
1. *Speed.* The normalised pacer must move $u$ from $u^*$ to $\kappa u^*$. For $\kappa=0.5$ on MBPP (ID-only), PD spent only 95% of the budget over $T=1500$. Asymptotically it is equivalent; in finite time it lags.
2. *The cap.* It needs $\kappa\lambda^*<\lambda_{\max}$; true here by a factor of about 2,500.

**Check.**
- Synthetic: the uncalibrated KKT gap is 0.005 pp for κ∈{1, 1.5, 2, 3, 5}, identical to no shift (`obs1_thm1_gap.csv`).

## Lemma 1 and Theorem 1 (heterogeneous shifts defeat every scalar price)

**Lemma 1.** For any feasible policy $\pi$:
$$Q^*-\mathbb E\langle\pi,q\rangle=\lambda^*(b-\mathbb E\langle\pi,c\rangle)+\mathbb E\sum_m\pi_m\Delta_{\text{Lag}}(x,m),\qquad \Delta_{\text{Lag}}(x,m)=\max_k(q_k-\lambda^*c_k)-(q_m-\lambda^*c_m)\ge0.$$

*Proof.* Start from $Q^*=\lambda^*b+\mathbb E\max_k(q_k-\lambda^*c_k)$. Subtract $\mathbb E\langle\pi,q\rangle$, add and subtract $\lambda^*\mathbb E\langle\pi,c\rangle$, and use $\sum_m\pi_m=1$. Both terms are nonnegative. ∎

So the loss equals unused budget times the price, plus the expected "wrong-side-of-the-hyperplane" gap.

**Theorem 1.** Suppose there are sets $S_{\text{low}}$ and $S_{\text{high}}$ of positive probability such that:
- on $S_{\text{low}}$ the KKT-optimal upgrade $i\to j$ has a perceived chord $r^{\text{hat}}\le\tau_{\text{low}}$;
- on $S_{\text{high}}$ the KKT-optimal choice is the *cheaper* arm $i'$, yet its perceived chord satisfies $r^{\text{hat}}\ge\tau_{\text{high}}>\tau_{\text{low}}$;
- the margin on both sets is $\varepsilon$.

Then every scalar $\lambda$ (and every trajectory $\lambda_t$ independent of $x_t$) loses at least $\varepsilon\min(P(S_{\text{low}}),P(S_{\text{high}}))$.

*Proof.* Fix $\lambda$.
- If $\lambda>\tau_{\text{low}}$: on $S_{\text{low}}$, $(q_i-\lambda\hat c_i)-(q_j-\lambda\hat c_j)=(\hat c_j-\hat c_i)(\lambda-r^{\text{hat}})>0$, so $j$ is never chosen and each such query pays $\ge\varepsilon$.
- Otherwise $\lambda\le\tau_{\text{low}}<\tau_{\text{high}}$: on $S_{\text{high}}$ the upgrade to $j'$ wins, so $i'$ is never chosen and each such query pays $\ge\varepsilon$.

Apply Lemma 1. For a trajectory, independence of $\lambda_t$ and $x_t$ (i.i.d. stream) and Fubini's theorem average the same bound over the law of $\lambda$. ∎

**Intuition.** One price cannot be both low (to buy the under-predicted upgrades) and high (to refuse the over-predicted ones) at the same time.

**Scope.** On *bursty* streams $\lambda_t$ depends on the slice, independence fails, and the bound need not hold.

**Check.**
- *Model-heterogeneous* (mid arm ×ρ): the uncalibrated gap is 1.8, 4.5, 9.1 and 13.6 pp for ρ=1.5, 2, 3, 5. The calibrated gap is ≤0.013 pp.
- *Query-heterogeneous* (half the queries ×ρ): 0.4, 1.3, 3.5 and 3.9 pp.
- *Run-length scope:* with η=0.1 the gap to the LP at the same spend falls from 4.2 pp (i.i.d., L=1) to 1.0 pp (bursts of L=2000). With η=0.005 it does not fall (7.0→7.9 pp), because $1/G$ exceeds L. The Remark's "$L\gg1/\eta$" condition is confirmed (`thm1_runlength.csv`, `figures/syn_obs1_thm1_prop2.png`).

## Proposition 2 (who is starved)

**Statement.** Assume ID costs are calibrated, costs are order-preserving, and OOD costs are under-predicted ($\bar c_{\text{OOD}}(\lambda^*_{ID})>b$). Then $\lambda_{\text{mix}}>\lambda^*_{ID}$, and
$$L_{\text{starve}}\ge\lambda^*_{ID}\,(b-\bar c_{ID}(\lambda_{\text{mix}}))\ge\lambda^*_{ID}\tfrac{\pi}{1-\pi}(\bar c_{OOD}(\lambda_{\text{mix}})-b).$$

*Proof.*
1. *Monotonicity.* Revealed preference at $\lambda_1<\lambda_2$ gives $(\lambda_2-\lambda_1)(\hat c_{a_1}-\hat c_{a_2})\ge0$, so $\hat c$ (and, by order preservation, $c$) of the choice is non-increasing in $\lambda$. Since the mixture overspends at $\lambda^*_{ID}$, clearing requires $\lambda_{\text{mix}}>\lambda^*_{ID}$.
2. *Sandwich.* On an ID query, optimality at both prices gives $\lambda^*_{ID}(\hat c_{m_1}-\hat c_{m_2})\le q_{m_1}-q_{m_2}$. Take expectations; then the budget identity $(1-\pi)\bar c_{ID}+\pi\bar c_{OOD}\le b$ gives the last inequality. ∎

The mirror case ($\rho<1$) gives OOD starvation (Cor. 2.1).

**Check.** In all 9 rows with $\rho_{OOD}>1$, simulated loss ≥ middle bound ≥ tight bound. For example, at π=0.4, ρ=2 the values are 7.91 ≥ 6.45 ≥ 6.44 pp. With ρ<1 the uncalibrated OOD quality is far below the calibrated one (62.9% vs 78.1% at ρ=0.33, π=0.2): OOD starvation (`prop2_starvation.csv`).

*Note:* in that simulation, π=0.6 was capped at an actual π=0.5 by pool size. The bound was evaluated with the actual π.

## Proposition 3 (concavity and the cost of a noisy price)

**Statement.**
1. $Q^*(b)$ is concave and non-decreasing.
2. If $\lambda_t\perp x_t$, then $\mathbb E[Q(\lambda_t)]\le\mathbb E[Q^*(B_t)]\le Q^*(\bar b)$.
3. Under $\mu_Q$-strong concavity the gap is $\ge\frac{\mu_Q}2\mathrm{Var}(B_t)$.

*Proof.*
1. Mixing two optimal policies is feasible for the mixed budget.
2. Given $\lambda_t$, the policy is feasible for budget $B_t$, so $Q(\lambda_t)\le Q^*(B_t)$. Then apply Jensen's inequality to concave $Q^*$.
3. Use $h(u)=Q^*(\bar b)+\lambda(u-\bar b)-Q^*(u)\ge\frac{\mu_Q}2(u-\bar b)^2$ and $\mathbb E(B_t-\bar b)=0$. ∎

**Check.** A stationary PD run with η from 0.001 to 1:

| η | Var$(B_t)$ | Jensen loss (pp) |
|---|---|---|
| 0.001 | 0.006 | 0.005 |
| 0.02 | 0.136 | 0.13 |
| 0.08 | 0.85 | 0.70 |
| 0.3 | 4.16 | 3.96 |
| 1 | 11.3 | 11.2 |

The loss is monotone in the variance. $\mathbb E Q(\lambda_t)\le\mathbb E Q^*(B_t)$ holds up to interpolation error ≤0.0002 (`prop3_jensen.csv`, `figures/syn_prop3_prop4.png`).

## Proposition 4 (bounded Gram vs RLS wind-up)

Parts 1–4: $\lambda_{\min}(A_t+\mu I)\ge\mu$; $\lambda_{\max}<\mu+R^2/(1-\gamma)$; $\|b_t\|<B_yR/(1-\gamma)$; $\|w_t\|<B_yR/(\mu(1-\gamma))$. The proofs are in B5 (Rayleigh quotient, triangle inequality, submultiplicativity).

**Part 2 (RLS).** By Sherman–Morrison, $P_t^{-1}=\gamma^tP_0^{-1}+A_t$. For $v\perp$ the span of all regressors, $P_tv=\gamma^{-t}P_0v$. ∎

**Check.**
- $\lambda_{\min}=30.000$ at all $t$.
- $\|w\|\le0.66$ against a bound of 22.4. The bound holds but is 30–40× loose.
- RLS $P$ on the dormant coordinate equals $0.25\gamma^{-t}$ to machine precision (`prop4_gram_vs_rls.csv`).

## Proposition 5 (no ex-ante mask is a hard cap)

**Statement.** If the router's decision is measurable before the bill, and the bill has positive conditional probability of exceeding the remaining budget, then no mask based on $\hat c$ guarantees $\sum c\le B$ almost surely.

*Proof.* At a step where the mask admits arm $m$, the event $\{c_{t,m}>B-C_{t-1}\}$ has positive probability. The decision cannot depend on $c_{t,m}$, so on that event the budget is exceeded. ∎

**Check.** A mask "admit only if the predicted cost fits" over T=200 with mean-one Pareto bills overruns in 4.7% (tail index α=5) to 14.8% (α=1.5) of runs (`prop5_overrun.csv`). On real streams, even a validation-max guard overran in 0.8% of EWMA-calibrated streams.

## Gauss–Seidel leakage constant (thesis §3.7)

Derived and checked in B6: $w_{sh}^*=\frac{75}{173}p_1\Delta$. Simulated: 0.068/0.209/0.346/0.557 vs formula 0.070/0.209/0.349/0.558.
