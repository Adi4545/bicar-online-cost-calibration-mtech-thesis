# Part B — Every formula from first principles

Notation. Query $x_t$ arrives at step $t=1..T$. There are $M$ models (arms). $q_m(x)\in[0,1]$ is the realised quality and $c_m(x)>0$ the realised dollar bill. $\hat q_m(x)$ and $\hat c_m(x)$ are the ex-ante predictions (Ridge on TF-IDF+SVD features). $b$ is the average per-query budget, so the total budget is $B=Tb$. The router picks one arm $m_t$ per query, sees only the bill $c_{t,m_t}$ afterwards, and **never sees a quality label**.

Each item uses the same layout: **What → Why → Derivation → Worked example → Why this value → What breaks**.

## B1. The routing rule $m_t=\arg\max_m(\hat q_m-\lambda \hat c^{\text{eff}}_m)$

**What.** Score every arm by "predicted quality minus price × predicted cost" and take the best (`src/routing/bicar.py:186,194`).

**Why.** This is the only rule that is optimal for a budgeted problem with one coupling constraint. The derivation shows why.

**Derivation (budgeted LP → Lagrangian → per-query argmax).** Let $p_t\in\Delta_M$ be a randomised choice. The offline problem is
$$\max_{p}\ \tfrac1T\sum_t\sum_m p_{t,m}q_{t,m}\quad\text{s.t.}\quad \tfrac1T\sum_t\sum_m p_{t,m}c_{t,m}\le b .$$
Attach a multiplier $\lambda\ge0$ to the single budget constraint:
$$\mathcal L(p,\lambda)=\lambda b+\tfrac1T\sum_t\sum_m p_{t,m}(q_{t,m}-\lambda c_{t,m}).$$
For fixed $\lambda$ the maximisation separates across queries. A linear function on a simplex is maximised at a vertex, so the best response is $p_t=e_{m_t}$ with $m_t=\arg\max_m(q_{t,m}-\lambda c_{t,m})$. Maximising gives the dual function $g(\lambda)=\lambda b+\frac1T\sum_t\max_m(q_{t,m}-\lambda c_{t,m})$. The LP is feasible and bounded, so strong duality gives $\mathrm{OPT}(b)=\min_{\lambda\ge0}g(\lambda)$ (Prop 1). Simulation confirms this: the LP value equals $\min g$ to 5 decimals at every budget (`results/synthetic/prop1_duality.csv`).

**KKT conditions.** $(p^*,\lambda^*)$ is optimal iff three conditions hold:
1. Every chosen arm maximises $q-\lambda^*c$ (stationarity / pointwise maximality).
2. $\bar c(p^*)\le b$ (primal feasibility).
3. $\lambda^*\ge0$ and $\lambda^*(b-\bar c)=0$ (complementary slackness).

**$\lambda$ as a price.** By the envelope theorem $\partial\mathrm{OPT}/\partial b=\lambda^*$. So $\lambda^*$ is the marginal quality bought by one more dollar of average budget, in quality per dollar. The rule "upgrade from $i$ to $j$ iff $(q_j-q_i)/(c_j-c_i)>\lambda$" is a marginal-utility-per-dollar test.

**Worked example.** Take $\hat q=(0.60,0.75,0.85)$ and $\hat c=(1,4,12)\times10^{-4}$\$. Work in units of $10^{-4}$\$.
- The pairwise chords are $r_{1\to2}=0.15/3=0.050$, $r_{2\to3}=0.10/8=0.0125$ and $r_{1\to3}=0.25/11=0.0227$.
- If $\lambda<0.0125$ the router picks arm 3. If $0.0125<\lambda<0.05$ it picks arm 2. If $\lambda>0.05$ it picks arm 1.
- At $\lambda=0.02$ the scores are $(0.58,0.67,0.61)$, so arm 2 wins.

**Why this rule.** It needs only one scalar to be learned online. It is exactly optimal when $\hat q,\hat c$ are correct and the stream is stationary. It decomposes per query, so the cost is $O(M)$ per decision.

**What it misses.**
- It is only as good as $\hat q$ and $\hat c$. Wrong costs give the wrong argmax for *every* $\lambda$; Theorem 1 formalises this.
- A deterministic argmax cannot represent the fractional optimum on the one tie query. That costs $O(1/T)$; measured: ≤0.005 pp, `prop1_duality.csv`.
- It ignores the risk of bills (variance).

**Alternatives.**
- Randomised tie-splitting.
- Per-slice prices $\lambda_{\text{ID}},\lambda_{\text{OOD}}$, which need the slice label.
- Risk-adjusted scores $\hat q-\lambda(\hat c+\kappa\sigma)$ (`predictors.py` has an unused `ucb_kappa`).
- Contextual bandits with a knapsack constraint (BwK), which also learn quality but need labels.

## B2. The dual pacer as projected online (sub)gradient descent

**What.** `pd_base` updates $\lambda_{t+1}=\Pi_{[0,\lambda_{\max}]}\big(\lambda_t+\frac{\eta}{b}\cdot\frac{c_t-b}{b}\big)$ with $\lambda_{\max}=100/b$ (`bicar.py:125-127,260-262`).

**Derivation.** By Danskin's theorem, $\partial g/\partial\lambda=b-\bar c(\lambda)$. The realised $c_t$ is an unbiased one-sample estimate of $\bar c(\lambda_t)$ on an i.i.d. stream. So $-(b-c_t)=c_t-b$ is a stochastic sub-gradient of $-g$. Stepping along it is projected stochastic gradient descent on the convex dual $g$. The projection onto $[0,\lambda_{\max}]$ keeps $\lambda\ge0$, which is the dual feasibility condition.

**Dimension check (why the $1/b^2$).** Put $u=\lambda b$; it is dimensionless and equals the quality a whole budget unit is worth. The update becomes $u_{t+1}=u_t+\eta\,(c_t-b)/b$. So $\eta$ is a dimensionless step on the *relative* overspend, and the same $\eta$ means the same thing on a \$10^-^6 benchmark and a \$10^-^2 benchmark. $\lambda_{\max}=100/b$ means $u\le100$. That is non-binding unless a severe shock occurs: the static operating point on the 10 folds is $u^*=\lambda_0b\in[0.016,0.057]$ (median 0.039; `results/real_checks/pacer_gain.csv`), so $u_{\max}=100$ is about 2,500× the operating price.

**Regret.** Projected OGD on a convex function with sub-gradient norm $\le G$ over a domain of diameter $D$ satisfies
$$\sum_t g(\lambda_t)-\min_\lambda\sum_t g(\lambda)\le \frac{D^2}{2\eta}+\frac{\eta G^2T}{2},$$
which is minimised by $\eta^*=D/(G\sqrt T)$ and gives regret $DG\sqrt T$.
- Normalised, $G\approx\mathrm{sd}(c_t/b)$, about 1–3 here.
- $D=|u_0-u^*|$ is *small* because $\lambda_0$ is calibrated on validation data and $u^*$ itself is only about 0.04. With $T=1500$, $D\approx0.02$–0.04 and $G\approx1$–2, $\eta^*\approx D/(G\sqrt T)\approx3\times10^{-4}$–$10^{-3}$.
- This first-principles estimate predicts that a step **smaller than 0.02** is better when $\lambda_0$ is good. The $\eta$ sweep confirms it (§C, finding F1).

**Step response and oscillation (linearisation).** Near $u^*$, write $\bar c(u)/b\approx1-k\,(u-u^*)$ with $k=|d(\bar c/b)/du|$. Taking expectations of the update gives $e_{t+1}=(1-G)e_t$ with $e_t=u_t-u^*$ and loop gain $G=\eta k$. The behaviour depends on $G$:

| $G$ | Behaviour |
|---|---|
| $0<G<1$ | Monotone convergence; time constant $1/G$ steps |
| $1<G<2$ | Damped oscillation (overshoot every step) |
| $G>2$ | Divergence, until the projection clips; this is the **bang-bang** regime |

The stochastic part makes $u_t$ an AR(1) process: $\mathrm{Var}(u)=\eta^2\sigma^2/(1-(1-G)^2)\approx\eta\sigma^2/(2k)$ for small $G$, where $\sigma^2=\mathrm{Var}(c_t/b)$. So the price noise grows like $\sqrt\eta$.

On the real folds the median $k$ gives these gains (`pacer_gain.csv`):

| $\eta$ | Median $G$ | Regime |
|---|---|---|
| 0.005 | 0.10 | Monotone |
| 0.02 | 0.42 | Monotone |
| 0.08 | 1.67 | Oscillatory |
| 0.25 | 5.2 | Unstable |

This matches where quality collapses in the sweep (between 0.05 and 0.08). See `figures/syn_leakage_ewma_pacer.png`, right panel.

**Worked example.** Let $b=1$ (normalised), $\eta=0.02$, and suppose a 3× bill arrives ($c_t=3b$). Then $\Delta u=0.02\times2=0.04$. If $u^*=1$, one such bill raises the price by 4%. A 300× AutoBench bill would raise it by $0.02\times299\approx6$, i.e. six times the whole operating price. This is Prop 3's heavy-tail bang-bang.

**Variants in the code.**
- **EMA pacer:** $e\leftarrow(1-\beta)e+\beta(c-b)/b$, then step $\eta e/b$, with $\beta=0.10$ and $\eta=0.05$. It low-pass filters the gradient. The filter's memory is $1/\beta=10$ steps. It adds phase lag, and lag in a feedback loop reduces stability margins.
- **Pathwise:** the price is boosted by $(b/b_{\text{rem}})^{1.5}$, where $b_{\text{rem}}$ is the remaining budget per remaining step. It is a nonlinear "panic" term near budget exhaustion. **1.5 has no recorded justification** (the docstring says "ADP-HT-style"). Exponent 0 removes the pressure; larger exponents react harder.

**What breaks.**
- $\eta$ too large → oscillation and the Jensen loss of Prop 3.
- $\eta$ too small → slow response after a mid-stream shift; the budget is under- or over-used until $\lambda$ catches up, about $1/G$ steps.
- Non-i.i.d. order (bursts): $\lambda_t$ then tracks the *current* slice. That is good if bursts are longer than $1/G$, which is the scope of Theorem 1 part 2.

**Alternatives.**
- A decreasing step $\eta_t\propto1/\sqrt t$, which has a regret guarantee but is slow after late shifts.
- AdaGrad-style normalisation by running $\mathrm{sd}(c/b)$.
- Mirror descent on $\log\lambda$ (multiplicative updates, scale-free).
- Re-solving the LP on a window (the "re-solve" heuristic of online LP).

## B3. Log-residual calibration, clipping and Jensen bias

**What.** After a bill, the router observes $y_t=\log(c_t/\hat c_{t,m_t})$, clipped to $\pm$`clip_y`$=3$ (`bicar.py:205-206`). The calibrated cost is $\hat c^{\text{eff}}_m=\hat c_m\exp(\mathrm{clip}(\hat\delta_m,-2.2,2.5))$ (`bicar.py:176-179`).

**Why log space.**
1. Cost shifts are *multiplicative*: a price change, a tokenizer or a prompt-length factor multiplies the bill. In logs they become additive offsets that a linear model can learn.
2. Bills span orders of magnitude (\$10^-^6–\$10^-^1). Squared error on raw dollars would be dominated by the largest bills.
3. A multiplier $\exp(\cdot)$ keeps $\hat c^{\text{eff}}>0$ automatically.

**Clipping.**
- `clip_y=3` bounds one observation's influence to a ×20 ratio ($e^3=20.1$). It is a Huber-like robustness device, and it is what makes Prop 4's bound $B_y$ finite.
- `clip_corr=[-2.2,2.5]` bounds the *applied* multiplier to $[e^{-2.2},e^{2.5}]=[0.11,12.2]$.
- **Provenance:** both were set in decision D06 (`rescue/c2_contamination_and_external_data_report.md` row (c)). The pilot used clip_y=4 and clip_corr=±3.5, and no sweep is recorded.
- $e^{2.5}=12.2$ coincides with the largest per-model LODO shift (12.03×) shown in thesis Fig. 1(b). Nothing records that this was the reason.

**Jensen bias.** The estimator learns the *mean of the log ratio*, $\mathbb E[\delta]$. Spend depends on the *mean bill*, $\mathbb E[c]=\hat c\,\mathbb E[e^\delta]\ge\hat c\,e^{\mathbb E\delta}$ by Jensen's inequality ($\exp$ is convex). For lognormal residuals the gap is the factor $e^{\sigma^2/2}$.
- On SPROUT the per-arm residual sd is about 0.57, so the factor is about 1.17–1.31. The calibrated cost therefore *under-states* the mean bill by about 17%.
- On RouterBench ID (sd ≈ 0.16–0.19) the factor is only 1.02.
- On Chinese-Eval OOD (sd 1.21) it is 2.18. Values are in `results/real_checks/jensen.csv`.
- This bias is roughly *uniform* across arms, so by Observation 1 the pacer absorbs it: $\lambda$ simply settles higher. That is why it does not show up as overspend.
- The ex-ante predictor uses Duan smearing (clipped to [0.5,3]) for the same reason (`predictors.py`).

**Worked example.**
- Suppose $\hat c=2\times10^{-4}$ and $c=5\times10^{-4}$. Then $y=\ln2.5=0.916$, inside the clip.
- Now suppose a reasoning model bills 300× its prediction. Then $y=5.70$ is clipped to 3, so the update sees a ratio of only 20×.
- If $\hat\delta=3.1$ were learned, it would be applied as 2.5, i.e. a multiplier of 12.2.

**What breaks.**
- A too-tight `clip_corr` cannot express real shifts: MBPP's median OOD ratio is 5.99× ($\ln=1.79$), so a bound of ±1 would lose most of the correction.
- A too-tight `clip_y` biases the learned mean toward 0 whenever genuine shifts exceed it.
- A too-loose `clip_y` lets one heavy-tailed bill swing $w$.

**Alternatives.**
- Learn $\log\mathbb E[e^\delta]$ directly (smearing per arm).
- Huber or quantile loss instead of clipping.
- Model a variance as well and use a $\hat c\,e^{\hat\delta+\hat\sigma^2/2}$ correction.

## B4. EWMA as weighted least squares (EWMA-PM baseline)

**What.** Per arm $m$: $N_m\leftarrow\gamma N_m+1$, $S_m\leftarrow\gamma S_m+y$, and $\theta_m=S_m/(N_m+\mu)$ with $\gamma=0.95$ and $\mu=2$ (`baselines.py`). The baseline is updated only when arm $m$ is chosen.

**Derivation.** $\theta_m$ minimises $J(\theta)=\sum_{s}\gamma^{n-s}(y_s-\theta)^2+\mu\theta^2$, where the sum runs over the visits of arm $m$. Setting $J'(\theta)=0$ gives $\theta=\frac{\sum\gamma^{n-s}y_s}{\sum\gamma^{n-s}+\mu}=S/(N+\mu)$. So it is ridge-regularised, exponentially weighted least squares on an intercept.

**Memory, bias and variance.**
- The effective sample size is $N_\infty=1/(1-\gamma)$: 20 visits for γ=0.95 and 66.7 for 0.985.
- The half-life is $\ln0.5/\ln\gamma$: 13.5 visits for γ=0.95 and 45.9 for 0.985.
- Under stationarity with noise $\sigma^2$, the variance is about $\sigma^2\frac{1-\gamma}{1+\gamma}$, so a small $1-\gamma$ means low variance.
- Under drift at rate $\delta$ per visit, the lag bias is about $\delta\gamma/(1-\gamma)$, so a small $1-\gamma$ means high bias.
- Minimising the MSE gives the classic $1-\gamma\propto(\delta/\sigma)^{2/3}$ trade-off.

**Step lag (exact).** After a step change $\Delta$ starting from zero,
$$\theta_n=\Delta\,\frac{S_n}{S_n+\mu},\qquad S_n=\frac{1-\gamma^n}{1-\gamma}.$$
The time to reach half of $\Delta$ solves $S_n=\mu$:

| Estimator | Visits to reach $\Delta/2$ |
|---|---|
| EWMA-PM | 2.1 |
| BiCaR per-model (0.985, 15) | 16.9 |
| BiCaR shared (0.992, 30) | 34.2 |

Simulation and theory coincide (`results/synthetic/ewma_step.csv`, `figures/syn_leakage_ewma_pacer.png`).

**Permanent shrinkage of the ridge anchor.** Even at steady state, $\theta_\infty=\Delta\frac{1}{1+\mu(1-\gamma)}$:

| Estimator | $\mu(1-\gamma)$ | Fraction of shift learned | A 5× shock is learned as |
|---|---|---|---|
| EWMA-PM | 0.10 | 90.9% | 4.32× |
| BiCaR per-model | 0.225 | 81.6% | 3.72× |
| BiCaR shared | 0.24 | 80.6% | — |

A true 5× shock is therefore learned as at most about 3.7× by the BiCaR per-model block alone. This shrinkage is the price of the anchor that prevents wind-up. It is a design trade-off, not a bug, but it was never stated in the thesis.

**Alternatives.**
- Decayed regularisation $\mu\gamma^t$. That is exactly the "Unbounded-RLS" behaviour and reintroduces wind-up.
- Kalman filtering with an explicit drift variance.
- Change-point detectors (CUSUM) that reset the memory.

## B5. Discounted Gram with a ridge anchor (shared and per-model blocks)

**What.** $A_t=\gamma A_{t-1}+\psi_t\psi_t^\top$, $b_t=\gamma b_{t-1}+y_t\psi_t$ and $w_t=(A_t+\mu I)^{-1}b_t$. The shared block uses $\psi=[1,x_{ctx}]$ (19 dimensions), $\gamma_{sh}=0.992$ and $\mu_{sh}=30$, and it is re-solved every 5 steps (every step while $t<20$). The per-model block uses $\psi_m=[1,x_3]$ ($x_3$ is the non-ASCII ratio), $\gamma_m=0.985$ and $\mu_m=15$, and it is solved in closed form (`bicar.py:225-257`).

**Variational form.** $w_t=\arg\min_w\sum_s\gamma^{t-s}(y_s-\psi_s^\top w)^2+\mu\|w\|^2$. The data term is forgotten but the anchor $\mu\|w\|^2$ is **not**.

**Why $\lambda_{\min}\ge\mu$.** For any unit vector $v$, $v^\top(A_t+\mu I)v=\sum_s\gamma^{t-s}(\psi_s^\top v)^2+\mu\ge\mu$. So the inverse has norm at most $1/\mu$. In particular, a direction never excited (a dormant feature such as `non_ascii_ratio` on English text) keeps eigenvalue exactly $\mu$ and its weight stays at 0. Simulation gives $\lambda_{\min}=30.0$ at every $t$ (`prop4_gram_vs_rls.csv`).

**Wind-up without the anchor.** Forgetting-factor RLS with $P_t=(\gamma^tP_0^{-1}+A_t)^{-1}$ has, along a dormant direction, $P_t=P_0\gamma^{-t}$.
- Simulated with γ=0.99 and $P_0=0.25$, it reaches $3.1\times10^{12}$ at $t=3000$, exactly the formula.
- Any later small excitation of that direction then produces a huge gain, and $w$ explodes. On real folds: max $\|w_{sh}\|$ reaches about $10^5$–$10^6$ with T=6000, and quality drops by about 2 pp (§C, failure modes).

**Norm bound.** $\|w_t\|\le B_yR/(\mu(1-\gamma))$. With $B_y=3$, $\mu=30$ and $\gamma=0.992$ it is $12.5R$. For $R\approx21$ (19 features clipped at ±5) the bound is about 265: finite but vacuous as a multiplier. The observed $\|w\|$ is about 0.3. The *output* clip [−2.2, 2.5] is what actually bounds the applied correction.

**Worked example.** With $\gamma_{sh}=0.992$ the effective window is 125 queries. With $\mu=30$ the steady-state intercept learns 125/155 = 80.6% of a uniform shift.

**Resolve-every.** Re-solving the 19×19 system every 5 steps instead of every step is a pure compute saving: $w$ is stale by at most 4 observations, about 3% of the 125-query memory. The sweep shows this is flat.

**Alternatives.**
- Sliding-window ridge.
- Directional forgetting (forget only excited directions).
- EFRA / GF-RLS (Salgado 1988; Lai & Bernstein 2024), the prior art this proposition credits.
- Kalman filtering with a random-walk prior.

## B6. The hierarchical decomposition and Gauss–Seidel leakage

**What.** $\hat\delta_{t,m}=w_{sh}^\top\psi(x_t)+w_m^\top\psi_m(x_t)$. The shared block is fitted to $y-w_{m_t}^\top\psi_m$ and the per-model block to $y-w_{sh}^\top\psi$, alternately: one Gauss–Seidel / backfitting sweep per observation.

**Why.** Shifts have two sources:
- *Query-driven* shifts (OOD domain, prompt length) move all arms together. Shared pooling learns these from every bill, at $M\times$ the data rate.
- *Model-driven* shifts (one provider's price hike, one tokenizer) move one arm. The per-model block captures these.

This is the hybrid-LinUCB / mixed-effects idea.

**Identifiability problem.** Both blocks contain an intercept, so the split of a common offset between them is not identified. Only the ridge penalties decide it.

For a single-arm shock $\Delta$ on arm 1 visited with probability $p_1$, the coupled fixed point is
$$w_{sh}^*=\frac{c_m}{(1+c_{sh})(1+c_m)-1}\,p_1\Delta,\qquad c_{sh}=(1-\gamma_{sh})\mu_{sh}=0.24,\ c_m=(1-\gamma_m)\mu_m=0.225 .$$
That is $w_{sh}^*=\frac{75}{173}p_1\Delta=0.434\,p_1\Delta$.

Simulation with the code constants matches within 3% at $p_1\in\{0.1,0.3,0.5,0.8\}$ (`gauss_seidel_leakage.csv`). Consequences:
- Unshocked arms are falsely inflated by $+0.01$ to $+0.11$ in log terms, i.e. +1% to +12%.
- The shocked arm learns a total of only 1.33–1.42 out of $\Delta=1.61$, i.e. 3.8–4.1× instead of 5×.

**What breaks.** On pure single-arm tariff shocks the simple per-arm EWMA-PM is faster, at 2 visits versus 17 to reach half of the shock, and it does not leak. This explains why EWMA-PM beats BiCaR-Hier on tariff shocks.

**Alternatives.**
- Remove the intercept from one block.
- Sum-to-zero constraints on $w_m$.
- Fit both jointly (a stacked ridge), which removes the order dependence but not the penalty-driven split.

## B7. Quantile guards: overspend bounds

**Markov.** For $c\ge0$, $P(c\ge k\,\mathbb Ec)\le1/k$.

**Cantelli.** $P(c-\mu\ge k\sigma)\le1/(1+k^2)$.

Both hold for every distribution but are very loose. On lognormal(σ=1) bills, $P(c>3\,\mathbb Ec)$ is 5.5% against Markov's 33% (`tail_bounds.csv`). They need the mean or variance, and with Pareto α≤2 the variance is infinite.

**Empirical quantile guard.** Use $u_m=\mathrm{Quantile}_q(c/\hat c)$ on validation. Under exchangeability it covers a fresh ID bill with probability about $q$ (conformal argument). **Under shift there is no guarantee.**

Median coverage over the 10 folds (`guard_coverage.md`):

| Level $q$ | ID coverage | OOD coverage |
|---|---|---|
| 0.90 | 0.90 | 0.67 |
| 0.95 | 0.95 | 0.78 |
| 0.99 | 0.99 | 0.96 |

A validation q95 guard therefore protects about 78% of OOD bills, not 95%.

**The "85th quantile".** The repository contains **no 85th-quantile parameter**. "omega85" in `omega85_pacer_fix/` is the version name "Omega 8.5" of a GPU model-search notebook. The quantile levels that do exist are:
- TrainP99, the 99th percentile of the training ratio (`run_e05_absorption_mechanism.py:99`);
- the ex-ante cap's q95/q99/max (my module);
- OOD-score thresholds q90/q95 (`src/models/ood.py`).

The sweep over q∈{0.5,…,1} below covers the 0.85 region.

## B8. The ex-ante cap (deployable pre-call admission)

**Rule.** Admit arm $m$ only if $\hat c^{\text{eff}}_m u_m\le B-\text{spent}$. Among admissible arms take the argmax; if none is admissible, abstain (`src/routing/ex_ante_cap.py:88-113`).

**Guarantee.** An overrun requires some admitted bill to exceed its own upper bound. So $P(\text{overrun})\le P(\exists t: c_t>\hat c_t^{\text{eff}}u)$. With $u=\max$ of validation this is small, but it is never 0 when the support is unbounded (Prop 5).

Measured over 10 folds × 2 budgets × 2 schedules × 3 seeds (`ex_ante_cap_quantile_sweep.md`):

| Guard level | Streams over budget | Bound violations per admitted call |
|---|---|---|
| q=0.95 | 20.8% | 0.15–0.17 |
| q=0.99 | 10–12.5% | — |
| max | 0–0.8% | — |

Quality is essentially the same (71.8–72.0%) because the cap binds only at the very end of the budget.

## B9. Hard-cap reserve and affordability mask (in `run_bicar_policy`)

**Reserve rule.** Force the cheapest arm if $B_{\text{rem}}\le(n_{\text{rem}}-1)\bar c_{fb}+0.5\,\bar c_{fb}$ (`bicar.py:168`). Reading: keep enough money to pay the cheapest arm's *prior mean* bill on every remaining step, plus half a step of slack.

**Mask.** Allow arm $m$ only if $\hat c^{\text{eff}}_m\le1.15\,\max(B_{\text{rem}}-(n_{\text{rem}}-1)\bar c_{fb},\bar c_{fb})$ (`bicar.py:189-190`). Reading: this query may spend what is above the reserve, plus 15%.

**Provenance.** No recorded justification for 0.5 or 1.15 (every constant in `src/` enters the git history in the initial snapshot commit `3b1961a` of 2026-11-26, and `git log -S` finds no later change). These are soft guards. They use the *prior mean* of the cheapest arm, so they can still overrun when the cheapest arm's real bills exceed that mean (Prop 5).

## B10. Initial price $\lambda_0$ (`calibrate_static_lambda`)

**What.** Bisection (45 iterations, initial upper bound 50/b, expanded ×4 up to 1e9) for the smallest $\lambda$ whose validation spend $\le b$, using $\hat q,\hat c$ to choose and the true validation $c$ to measure. It returns 1e8 if even the cheapest arm is unaffordable.

**Why.** It starts the pacer near $u^*$, which makes $D$ small in the regret bound and allows a small $\eta$.

**What breaks.** If the test stream's cost level differs (OOD, shocks), $\lambda_0$ is off and a small $\eta$ recovers slowly. The $\lambda_0$-multiplier sweep quantifies this.

## B11. Features and predictors

- **TF-IDF:** word 1–2-grams, `max_features=10000`, `sublinear_tf`, `min_df=2`, `max_df=0.98`.
- **SVD:** to 48 dimensions; the context uses 8 SVD dimensions plus 10 surface features, standardised and clipped at ±5.
- **Ridge:** `alpha=10` for $\hat q$ (one model per arm) and for the log-cost $\hat c$ with Duan smearing.

**Provenance.**
- The frozen config (`experiments/configurations/frozen_config.yaml`) records the values.
- The pilot used `svd_dim=32` and `max_features=8000`. D06 changed them to 48 and 10000 with no recorded comparison.
- `alpha` 10 vs the library default 3: no recorded justification.

**Why the choices.** Ridge on TF-IDF-SVD is a cheap, well-understood baseline. The log target matches the multiplicative structure; smearing corrects the retransformation (Jensen) bias. Clipping at ±5 limits the leverage of outliers.

**Alternatives.** HistGBR (the "0.08" in the request is the HGB *learning rate*, `predictors.py`), MLPs, and sentence embeddings.
