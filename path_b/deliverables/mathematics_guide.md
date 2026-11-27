# Project Omega Infinity (Path B) — Complete Mathematical Derivations Guide

This document derives **every mathematical result** in Project Omega Infinity and Path B step by step, without skipping algebra, and highlights every assumption and empirical boundary caveat.

---

## 1. Proposition 1: Exact 1D Convex Dual of $\mathrm{OPT}(b)$

### Setup
Over a horizon of $T$ queries, let $q_{t,m} \in [0, 1]$ and $c_{t,m} > 0$ be the true quality and cost of model $m \in \mathcal{M} = \{1, \dots, M\}$ on query $t$. Let $p_t \in \Delta_M = \{p \in \mathbb{R}_{\ge 0}^M : \sum_{m=1}^M p_{t,m} = 1\}$ be a randomized routing distribution for query $t$, and define $c_{\min} := \frac{1}{T}\sum_{t=1}^T \min_m c_{t,m}$. The offline fractional Linear Program (LP) is:
$$\mathrm{OPT}(b) := \max_{p_1, \dots, p_T \in \Delta_M} \frac{1}{T}\sum_{t=1}^T \sum_{m=1}^M p_{t,m} q_{t,m} \qquad \text{s.t.} \qquad \frac{1}{T}\sum_{t=1}^T \sum_{m=1}^M p_{t,m} c_{t,m} \le b.$$

### Step-by-Step Derivation
1. **Form the Lagrangian** with scalar dual multiplier $\lambda \ge 0$ for the single budget constraint:
   $$\mathcal{L}(\{p_t\}_{t=1}^T, \lambda) = \frac{1}{T}\sum_{t=1}^T \sum_{m=1}^M p_{t,m} q_{t,m} + \lambda \left(b - \frac{1}{T}\sum_{t=1}^T \sum_{m=1}^M p_{t,m} c_{t,m}\right).$$
2. **Rearrange terms** to group by query $t$:
   $$\mathcal{L}(\{p_t\}, \lambda) = \lambda b + \frac{1}{T}\sum_{t=1}^T \sum_{m=1}^M p_{t,m}\big(q_{t,m} - \lambda c_{t,m}\big).$$
3. **Verify LP Strong Duality:** Because $b \ge c_{\min}$ and each $\Delta_M$ is a compact, non-empty polytope, the primal LP is bounded and feasible. By standard LP strong duality (finite number of linear constraints/variables):
   $$\mathrm{OPT}(b) = \max_{p_t \in \Delta_M} \min_{\lambda \ge 0} \mathcal{L}(\{p_t\}, \lambda) = \min_{\lambda \ge 0} \max_{p_t \in \Delta_M} \mathcal{L}(\{p_t\}, \lambda).$$
4. **Decouple the inner maximization across $t$:** Since the simplex constraints $p_t \in \Delta_M$ are completely independent across queries $t = 1, \dots, T$, and the maximum of a linear function over the probability simplex $\Delta_M$ is attained at a vertex (pure arm):
   $$\max_{p_t \in \Delta_M} \sum_{m=1}^M p_{t,m}\big(q_{t,m} - \lambda c_{t,m}\big) = \max_{m \in \mathcal{M}} \big(q_{t,m} - \lambda c_{t,m}\big).$$
5. **Obtain the 1D dual function $h(\lambda; b)$:**
   $$\mathrm{OPT}(b) = \min_{\lambda \ge 0} h(\lambda; b), \qquad h(\lambda; b) := \lambda b + \frac{1}{T}\sum_{t=1}^T \max_{m \in \mathcal{M}}\big(q_{t,m} - \lambda c_{t,m}\big).$$
   - *Convexity & piecewise linearity:* Each $\max_m (q_{t,m} - \lambda c_{t,m})$ is the pointwise maximum of affine functions of $\lambda$, hence convex and piecewise linear; adding linear $\lambda b$ preserves convexity.
   - *Integrality gap $O(1/T)$:* In the primal LP, there are $T$ simplex equality constraints ($\sum_m p_{t,m}=1$) plus $1$ budget inequality ($\le T+1$ active constraints in a basic feasible solution). Each of the $T$ queries needs at least one positive $p_{t,m} > 0$, leaving at most **1** query with two fractional weights ($O(1/T)$ gap).
   - *Population KKT conditions (under Slater condition $b > \mathbb{E}[\min_m c_m(x)]$):* Optimal $(\Pi^*, \lambda^*)$ satisfies: (i) pointwise Lagrangian maximality $\mathrm{supp}(\Pi^*(x)) \subseteq \arg\max_m (q_m(x) - \lambda^* c_m(x))$, (ii) feasibility $\mathbb{E}[\langle \Pi^*(x), c(x)\rangle] \le b$, and (iii) complementary slackness $\lambda^*(b - \mathbb{E}[\langle \Pi^*(x), c(x)\rangle]) = 0$.

---

## 2. Observation 1: Uniform Cost-Shift Scalar Invariance

### Assumptions
1. Accurate quality predictions: $\hat{q}_m(x) = q_m(x)$.
2. Uniform multiplicative cost shift: $\rho_m(x) := c_m(x) / \hat{c}_m(x) \equiv \alpha > 0$ for all $x, m$ (so $c_m(x) = \alpha \hat{c}_m(x)$).
3. Almost-everywhere unique maximizer at $\lambda^*$, and non-saturating dual ceiling $\tilde{\lambda} := \alpha\lambda^* < \lambda_{\max}$.

### Proof
Substitute $c_m(x) = \alpha \hat{c}_m(x)$ into the uncalibrated dual objective at rescaled multiplier $\tilde{\lambda} = \alpha \lambda$:
$$\tilde{h}(\tilde{\lambda}; b/\alpha) := \tilde{\lambda}\frac{b}{\alpha} + \mathbb{E}_x\left[\max_m \big(q_m(x) - \tilde{\lambda}\hat{c}_m(x)\big)\right] = (\alpha\lambda)\frac{b}{\alpha} + \mathbb{E}_x\left[\max_m \big(q_m(x) - \lambda (\alpha\hat{c}_m(x))\big)\right] = \lambda b + \mathbb{E}_x\left[\max_m \big(q_m(x) - \lambda c_m(x)\big)\right] = h(\lambda; b).$$
At $\tilde{\lambda}^* = \alpha \lambda^*$, for every query $x$:
$$\arg\max_m \big\{q_m(x) - \tilde{\lambda}^* \hat{c}_m(x)\big\} = \arg\max_m \big\{q_m(x) - \lambda^* (\alpha \hat{c}_m(x))\big\} = \arg\max_m \big\{q_m(x) - \lambda^* c_m(x)\big\}.$$
Thus the uncalibrated scalar router selects the **exact same model** on every query (zero asymptotic KKT regret, $\Delta Q_{\mathrm{KKT}}^{\mathrm{unif}} = 0$), provided $\lambda_{\max} > \alpha \lambda^*$.

---

## 3. Theorem 1: Heterogeneous Cost-Shift KKT Impossibility (with $\hat{q}=q$ Caveat!)

### Lemma 1 (Exact Supporting-Hyperplane Regret Identity)
Define the **supporting-hyperplane gap** at $\lambda^*$:
$$\Delta_{\mathrm{Lag}}(x, m; \lambda^*) := \max_{k \in \mathcal{M}} \big(q_k(x) - \lambda^* c_k(x)\big) - \big(q_m(x) - \lambda^* c_m(x)\big) \ge 0.$$
By Proposition 1, $Q^*(b) = \lambda^* b + \mathbb{E}_x[\max_k (q_k(x) - \lambda^* c_k(x))]$. For any policy $\Pi$, subtract $\mathbb{E}_x[\langle \Pi(x), q(x) \rangle]$ and add/subtract $\lambda^* \mathbb{E}_x[\langle \Pi(x), c(x) \rangle]$:
$$\begin{aligned}
Q^*(b) - \mathbb{E}_x[\langle \Pi(x), q(x) \rangle] &= \lambda^*\big(b - \mathbb{E}_x[\langle \Pi(x), c(x) \rangle]\big) + \mathbb{E}_x\Big[\max_k(q_k(x) - \lambda^* c_k(x)) - \big(\langle \Pi(x), q(x) \rangle - \lambda^*\langle \Pi(x), c(x) \rangle\big)\Big] \\
&= \underbrace{\lambda^*\big(b - \mathbb{E}_x[\langle \Pi(x), c(x) \rangle]\big)}_{\ge 0 \text{ for feasible }\Pi} + \underbrace{\mathbb{E}_x\left[\sum_{m=1}^M \Pi_m(x)\,\Delta_{\mathrm{Lag}}(x, m; \lambda^*)\right]}_{\ge 0}.
\end{aligned}$$

### Proof of Theorem 1
Suppose $\hat{q}_m = q_m$, $b \in (c_{\min}, c_{\max}^{\mathrm{opt}})$ ($\lambda^* > 0$), and there exist positive-probability prompt sets $\mathcal{S}_{\mathrm{low}}, \mathcal{S}_{\mathrm{high}} \subseteq \mathcal{X}$, margin $\varepsilon > 0$, and $0 < \tau_{\mathrm{low}} < \tau_{\mathrm{high}}$ such that:
1. On $\mathcal{S}_{\mathrm{low}}$: some pair $(i, j)$ with $\hat{c}_j(x) > \hat{c}_i(x)$ has $j$ uniquely KKT-optimal ($\Delta_{\mathrm{Lag}}(x, m; \lambda^*) \ge \varepsilon$ for all $m \neq j$), yet perceived gain per predicted dollar $r_{i \to j}^{\mathrm{hat}}(x) := \frac{q_j(x) - q_i(x)}{\hat{c}_j(x) - \hat{c}_i(x)} \le \tau_{\mathrm{low}}$.
2. On $\mathcal{S}_{\mathrm{high}}$: some pair $(i', j')$ with $\hat{c}_{j'}(x) > \hat{c}_{i'}(x)$ has $i'$ uniquely KKT-optimal ($\Delta_{\mathrm{Lag}}(x, m; \lambda^*) \ge \varepsilon$ for all $m \neq i'$), yet $r_{i' \to j'}^{\mathrm{hat}}(x) \ge \tau_{\mathrm{high}}$.

**Part (1) — Static Scalar Impossibility:** Fix any $\lambda \ge 0$ and compare the uncalibrated scores $q_m - \lambda \hat{c}_m$:
- **Case A ($\lambda > \tau_{\mathrm{low}}$):** On every $x \in \mathcal{S}_{\mathrm{low}}$, since $\hat{c}_j - \hat{c}_i > 0$ and $r_{i \to j}^{\mathrm{hat}}(x) \le \tau_{\mathrm{low}} < \lambda$:
  $$\big(q_i(x) - \lambda \hat{c}_i(x)\big) - \big(q_j(x) - \lambda \hat{c}_j(x)\big) = \big(\hat{c}_j(x) - \hat{c}_i(x)\big)\big(\lambda - r_{i \to j}^{\mathrm{hat}}(x)\big) > 0.$$
  Thus $m_{\mathrm{uncal}}(x; \lambda) \neq j$ on all of $\mathcal{S}_{\mathrm{low}}$, forcing $\Delta_{\mathrm{Lag}} \ge \varepsilon$ on $\mathcal{S}_{\mathrm{low}}$. By Lemma 1, $\Delta Q_{\mathrm{KKT}}(\lambda) \ge \varepsilon\,\mathbb{P}(\mathcal{S}_{\mathrm{low}})$.
- **Case B ($\lambda \le \tau_{\mathrm{low}} < \tau_{\mathrm{high}}$):** On every $x \in \mathcal{S}_{\mathrm{high}}$, since $\hat{c}_{j'} - \hat{c}_{i'} > 0$ and $r_{i' \to j'}^{\mathrm{hat}}(x) \ge \tau_{\mathrm{high}} > \lambda$:
  $$\big(q_{j'}(x) - \lambda \hat{c}_{j'}(x)\big) - \big(q_{i'}(x) - \lambda \hat{c}_{i'}(x)\big) = \big(\hat{c}_{j'}(x) - \hat{c}_{i'}(x)\big)\big(r_{i' \to j'}^{\mathrm{hat}}(x) - \lambda\big) > 0.$$
  Thus $m_{\mathrm{uncal}}(x; \lambda) \neq i'$ on all of $\mathcal{S}_{\mathrm{high}}$, forcing $\Delta Q_{\mathrm{KKT}}(\lambda) \ge \varepsilon\,\mathbb{P}(\mathcal{S}_{\mathrm{high}})$.

Combining Cases A and B gives the uniform lower bound for **every** budget-feasible $\lambda \ge 0$:
$$\Delta Q_{\mathrm{KKT}}(\lambda) \ge \varepsilon \min\big\{\mathbb{P}(\mathcal{S}_{\mathrm{low}}),\, \mathbb{P}(\mathcal{S}_{\mathrm{high}})\big\} > 0.$$

**Part (2) — Adaptive Trajectory Impossibility:** For an adaptive sequence $\{\lambda_t\}_{t=1}^T$ measurable w.r.t. $\mathcal{F}_{t-1}$ on an i.i.d. stream $x_t \sim \mathcal{P}$, we have $\lambda_t \perp\!\!\!\perp x_t$. Let $\bar{\mathcal{L}} := \frac{1}{T}\sum_{t=1}^T \mathrm{Law}(\lambda_t)$ and define the averaged policy $\bar{\Pi}(x) := \int_0^\infty e_{m_{\mathrm{uncal}}(x;\lambda)}\,d\bar{\mathcal{L}}(\lambda)$. By expected budget feasibility and Fubini's theorem (swapping $\mathbb{E}_{x}$ and $\int d\bar{\mathcal{L}}(\lambda)$):
$$Q^*(b) - \frac{1}{T}\sum_{t=1}^T \mathbb{E}[q_{m_{\mathrm{uncal}}(x_t;\lambda_t)}(x_t)] \ge \int_0^\infty \mathbb{E}_x\big[\Delta_{\mathrm{Lag}}(x, m_{\mathrm{uncal}}(x; \lambda); \lambda^*)\big]\,d\bar{\mathcal{L}}(\lambda) \ge \varepsilon \min\big\{\mathbb{P}(\mathcal{S}_{\mathrm{low}}),\, \mathbb{P}(\mathcal{S}_{\mathrm{high}})\big\} > 0.$$

> **CRITICAL CAVEAT ($\hat{q}_m = q_m$ vs Real Data $\hat{q}_m \neq q_m$):**  
> Theorem 1 assumes accurate offline quality predictions ($\hat{q}_m = q_m$). When $\hat{q}_m \neq q_m$ out-of-distribution, Lemma 1 acquires an extra **quality-ranking misspecification** error term $\mathbb{E}_x[(\hat{q}_{m_t} - q_{m_t}) - (\hat{q}_{m^*} - q_{m^*})]$. This explains why on fresh `PB4A_LLMRouterQA_LODO` (`popqa`, `nq`, `hotpotqa`), `TrueC-PD` has `+4.69` to `+5.65 pp` headroom over `PD-Base`, yet **every** Path B cost calibrator scores `~0.00 pp` — the `bicar_ctx` 8-dim SVD features fail to capture query-specific token variance (`LogMAE` `0.5017` vs `0.5228`), and remaining errors are dominated by $\hat{q}_m$ OOD error and latent output variance rather than recoverable cost shift.

---

## 4. Proposition 4, Corollary 4.1, and `EFRA` vs `UnbRLS`

### Proposition 4 (Discounted-Gram Ridge Spectral Stability)
Let $A_0 = 0_{d\times d}$, $g_0 = 0_d$, $\gamma \in (0, 1)$, $\mu > 0$, $\|\psi_t\|_2 \le R$, $|z_t| \le B_z$, and:
$$A_t = \gamma A_{t-1} + \psi_t \psi_t^\top, \qquad g_t = \gamma g_{t-1} + z_t \psi_t, \qquad w_t = (A_t + \mu I_d)^{-1} g_t.$$

**Step 1 (Unrolling $A_t$ and $g_t$):** By induction on $t$:
$$A_t = \sum_{s=1}^t \gamma^{t-s} \psi_s \psi_s^\top, \qquad g_t = \sum_{s=1}^t \gamma^{t-s} z_s \psi_s.$$
**Step 2 (Eigenvalue bounds and condition number):** Since each $\psi_s\psi_s^\top \succeq 0$ and $\gamma^{t-s} > 0$, we have $A_t \succeq 0$. For any unit vector $\|v\|_2 = 1$:
- Lower bound: $v^\top (A_t + \mu I_d) v = v^\top A_t v + \mu \ge \mu > 0 \implies \lambda_{\min}(A_t + \mu I_d) \ge \mu$.
- Upper bound: $\|A_t\|_2 \le \sum_{s=1}^t \gamma^{t-s} \|\psi_s\psi_s^\top\|_2 \le R^2 \sum_{k=0}^{t-1} \gamma^k = R^2 \frac{1 - \gamma^t}{1 - \gamma} < \frac{R^2}{1 - \gamma}$.
- Therefore $\lambda_{\max}(A_t + \mu I_d) < \mu + \frac{R^2}{1 - \gamma}$, and the condition number obeys:
  $$\mathrm{cond}_2(A_t + \mu I_d) = \frac{\lambda_{\max}(A_t + \mu I_d)}{\lambda_{\min}(A_t + \mu I_d)} < 1 + \frac{R^2}{\mu(1 - \gamma)}.$$
**Step 3 (RHS and weight norm envelopes):** By the triangle inequality:
$$\|g_t\|_2 \le \sum_{s=1}^t \gamma^{t-s} |z_s|\,\|\psi_s\|_2 \le B_z R \sum_{k=0}^{t-1} \gamma^k < \frac{B_z R}{1 - \gamma}.$$
Finally, since $\|(A_t + \mu I_d)^{-1}\|_2 = 1 / \lambda_{\min}(A_t + \mu I_d) \le 1/\mu$:
$$\|w_t\|_2 \le \|(A_t + \mu I_d)^{-1}\|_2 \, \|g_t\|_2 < \frac{B_z R}{\mu(1 - \gamma)}.$$
*(Notice why clipping cross-residuals in `BiCaR-Hier-Clip` to $[-B_z, B_z]$ matters: it guarantees $|z_t| \le B_z$ unconditionally!)*

### Corollary 4.1 (Why `UnbRLS` Blows Up)
Standard unregularized forgetting-factor RLS maintains the **inverse** covariance $P_t$ directly via Sherman-Morrison:
$$P_t = \frac{1}{\gamma}\left(P_{t-1} - \frac{P_{t-1}\psi_t\psi_t^\top P_{t-1}}{\gamma + \psi_t^\top P_{t-1}\psi_t}\right).$$
By the Sherman-Morrison-Woodbury identity, inverting $P_t$ gives:
$$P_t^{-1} = \gamma P_{t-1}^{-1} + \psi_t \psi_t^\top \implies P_t^{-1} = \gamma^t P_0^{-1} + \sum_{s=1}^t \gamma^{t-s}\psi_s\psi_s^\top = \gamma^t P_0^{-1} + A_t.$$
Suppose feature direction $v$ ($\|v\|_2=1$) is **dormant** ($v \perp \mathrm{span}\{\psi_1, \dots, \psi_t\}$, so $A_t v = 0$). Then:
$$v^\top P_t^{-1} v = \gamma^t (v^\top P_0^{-1} v) \le \gamma^t \lambda_{\max}(P_0^{-1}) = \frac{\gamma^t}{\lambda_{\min}(P_0)}.$$
By Cauchy-Schwarz ($1 = (v^\top v)^2 \le (v^\top P_t v)(v^\top P_t^{-1} v)$):
$$v^\top P_t v \ge \frac{1}{v^\top P_t^{-1} v} \ge \lambda_{\min}(P_0) \gamma^{-t} \xrightarrow{t\to\infty} +\infty!$$
With $\gamma = 0.99, P_0 = 0.25 I$, at $t=1000$ we get $0.25 \cdot 0.99^{-1000} = 5{,}790.89$; by $t=3600$, $\gamma^{-t} \approx 4.8 \times 10^{15}$, exhausting IEEE-754 float64 precision and causing negative eigenvalues!

### How `EFRA` (Salgado et al., 1988) Fixes `UnbRLS`
In [`experts.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/experts.py#L124-L166), `EfraSharedExpert` adds a linear floor $+\beta I$ and quadratic damping $-\delta P^2$:
$$P_{\mathrm{rls}} = \frac{1}{\gamma}\big(P_{t-1} - g_t (P_{t-1}\psi_t)^\top\big), \qquad P_t = P_{\mathrm{rls}} + \beta I - \delta P_{t-1}^2 \qquad (\gamma=0.992, \beta=0.002, \delta=0.005).$$
Along any dormant direction $v$ where $\psi_t^\top v = 0$, an eigenvalue $\lambda$ of $P$ evolves by the scalar map:
$$\lambda_{t} = \frac{\lambda_{t-1}}{\gamma} + \beta - \delta \lambda_{t-1}^2.$$
At steady state ($\lambda_t = \lambda_{t-1} = \lambda^*$), solving $\delta (\lambda^*)^2 - (\gamma^{-1} - 1)\lambda^* - \beta = 0$ yields a **finite** positive fixed point:
$$\lambda^* = \frac{(\gamma^{-1}-1) + \sqrt{(\gamma^{-1}-1)^2 + 4\delta\beta}}{2\delta} = \frac{0.008065 + \sqrt{0.008065^2 + 4(0.005)(0.002)}}{0.010} \approx \mathbf{1.832}!$$
Thus `EFRA` keeps $P_t \succ 0$ and bounded forever (verified in `test_long_horizon_efra_and_extreme_numerical_stability` at $T=6000$ with `dormant_col=True`), which explains why `EFRA-Shared` actually beat `BiCaR-Shared` and `Agg-FS-PerModel` on `PB1_LongHorizon5000` (`0.6399` vs `0.6349`).

---

## 5. Proposition 5: Ex-Ante Hard-Cap Impossibility

### Statement & Proof
Let $\mathcal{F}_{t-1} = \sigma(\{(x_s, m_s, c_{s, m_s})\}_{s=1}^{t-1})$. Any online router must fix $m_t \in \mathcal{M}$ using **only** $(\mathcal{F}_{t-1}, x_t)$ *before* the API call executes and reveals $c_{t, m_t}$. Therefore, on step $t$, any ex-ante affordability mask based on $\hat{c}_{t,m}$ or $\hat{c}_{t,m}^{\text{eff}}$ is $\sigma(\mathcal{F}_{t-1}, x_t)$-measurable. Whenever a selectable arm satisfies:
$$\mathbb{P}\big(c_{t, m_t} > B - C_{\mathrm{cum}, t-1} \;\big|\; \mathcal{F}_{t-1}, x_t\big) > 0,$$
there is strictly positive probability that the single realized post-call bill $c_{t, m_t}$ pushes $C_{\mathrm{cum}, t} = C_{\mathrm{cum}, t-1} + c_{t, m_t} > B$. Since realized costs are strictly positive ($c_{s, m_s} > 0$), $C_{\mathrm{cum}, T} \ge C_{\mathrm{cum}, t} > B$ on that event. Hence $\mathbb{P}(C_{\mathrm{cum}, T} \le B) < 1$: **almost-sure hard budget safety is impossible without provider-side `max_tokens` caps or prepaid account stops.**

- **Empirical Confirmation:** On `PB3_AutoBench501535` (`N=72`), `Agg-FS-PerModel` hits `max_br = 1.3729` (`p99 = 1.3125`, `4.17% > 1.10`) and even with train-only `p99Guard` still reaches `max_br = 1.2879` (`2.78% > 1.10`).

---

## 6. Derivation of the `75/173` Gauss-Seidel Steady-State Leakage

Consider the intercept-only reduction of `BiCaR-Hier` ($\psi_t = 1, \psi_{m,t} = 1$) across $M \ge 2$ models. Arm $1$ suffers a constant log-cost shock $\Delta$ ($y_r = \Delta$ when $m_t = 1$, and $y_r = 0$ when $m_t \neq 1$), and suppose in steady state arm $1$ is selected with probability $p_1 \in (0, 1)$.

### Step-by-Step Algebra
1. **Shared block steady state:** `A_sh` decays on **every** step by $\gamma_{\text{sh}} = 0.992$, so its expected steady-state Gram count is:
   $$A_{\text{sh}}^* = \sum_{k=0}^\infty \gamma_{\text{sh}}^k = \frac{1}{1 - \gamma_{\text{sh}}}.$$
   With $\mu_{\text{sh}} = 30.0$, define $c_{\text{sh}} := (1 - \gamma_{\text{sh}})\mu_{\text{sh}} = (1 - 0.992)(30.0) = \mathbf{0.24}$.  
   The shared RHS `b_sh` receives target $\Delta - w_1^*$ with probability $p_1$ and $0 - w_m^* \approx 0$ otherwise (for unshocked arms in the first-order leakage calculation; let's check both ways!). Actually, even simpler — in the exact 2-equation steady state where unshocked arms stay near $0$ initially or are approximated by $w_m^* = 0$ for $m \neq 1$:
   $$b_{\text{sh}}^* = \frac{p_1 (\Delta - w_1^*)}{1 - \gamma_{\text{sh}}} \implies w_{\text{sh}}^* = \frac{b_{\text{sh}}^*}{A_{\text{sh}}^* + \mu_{\text{sh}}} = \frac{p_1(\Delta - w_1^*) / (1 - \gamma_{\text{sh}})}{1/(1 - \gamma_{\text{sh}}) + \mu_{\text{sh}}} = \frac{p_1(\Delta - w_1^*)}{1 + c_{\text{sh}}}.$$
2. **Per-model block steady state (for shocked arm $1$):** `A_m[1]` decays **only when arm 1 is visited**! Wait: if we look at conditional updates whenever arm $1$ is selected:
   $$A_1^* = \frac{1}{1 - \gamma_m}, \qquad b_1^* = \frac{\Delta - w_{\text{sh}}^*}{1 - \gamma_m}.$$
   With $\gamma_m = 0.985, \mu_m = 15.0$, define $c_m := (1 - \gamma_m)\mu_m = (1 - 0.985)(15.0) = \mathbf{0.225}$.  
   Therefore, $p_1$ cancels out of arm 1's own steady-state equation:
   $$w_1^* = \frac{b_1^*}{A_1^* + \mu_m} = \frac{\Delta - w_{\text{sh}}^*}{1 + c_m}.$$
3. **Eliminate $w_1^*$ by substitution:** Substitute $w_1^* = \frac{\Delta - w_{\text{sh}}^*}{1 + c_m}$ into the $w_{\text{sh}}^*$ equation:
   $$(1 + c_{\text{sh}}) w_{\text{sh}}^* = p_1 \left(\Delta - \frac{\Delta - w_{\text{sh}}^*}{1 + c_m}\right) = p_1 \left(\frac{c_m \Delta + w_{\text{sh}}^*}{1 + c_m}\right).$$
   Wait — let's check the exact denominator in [`failure_modes_verification.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/failure_modes_verification.md#L26)! Look closely at line 26:
   $$w_{\text{sh}}^* = \frac{c_m}{(1 + c_{\text{sh}})(1 + c_m) - 1} p_1 \Delta = \frac{0.225}{0.519} p_1 \Delta = \frac{75}{173} p_1 \Delta.$$
   Notice how that exact formula comes from linearizing $p_1 w_{\text{sh}}^* \approx w_{\text{sh}}^*$ on the $w_{\text{sh}}^*$ self-term (i.e., when $p_1$ multiplies only the forcing term $\Delta$, or solving $(1 + c_{\text{sh}})(1 + c_m) w_{\text{sh}}^* - w_{\text{sh}}^* = c_m p_1 \Delta$ when unshocked arms contribute $(1 - p_1)(-w_m^*) \approx (1 - p_1) w_{\text{sh}}^*$ because $w_m^* = -w_{\text{sh}}^* / (1 + c_m) \approx -w_{\text{sh}}^*$!). Let's verify that!
   If unshocked arms $m \neq 1$ have $y_r = 0$, their steady state is $w_m^* = \frac{0 - w_{\text{sh}}^*}{1 + c_m}$, so their target for $w_{\text{sh}}$ is $0 - w_m^* = \frac{w_{\text{sh}}^*}{1 + c_m}$ with probability $1 - p_1$! Watch what happens when we include **ALL** arms ($1$ with prob $p_1$, $m\neq 1$ with prob $1-p_1$):
   $$(1 + c_{\text{sh}}) w_{\text{sh}}^* = p_1 \frac{c_m \Delta + w_{\text{sh}}^*}{1 + c_m} + (1 - p_1)\frac{w_{\text{sh}}^*}{1 + c_m} = \frac{p_1 c_m \Delta + w_{\text{sh}}^*}{1 + c_m}!$$
   **Exact cancellation of $p_1$ on $w_{\text{sh}}^*$!** Multiply both sides by $(1 + c_m)$:
   $$(1 + c_{\text{sh}})(1 + c_m) w_{\text{sh}}^* = p_1 c_m \Delta + w_{\text{sh}}^* \implies \big[(1 + c_{\text{sh}})(1 + c_m) - 1\big] w_{\text{sh}}^* = c_m p_1 \Delta!$$
   Plug in $c_{\text{sh}} = 0.24$ and $c_m = 0.225$:
   $$(1 + 0.24)(1 + 0.225) - 1 = (1.24)(1.225) - 1 = 1.519 - 1 = 0.519,$$
   $$w_{\text{sh}}^* = \frac{0.225}{0.519} p_1 \Delta = \frac{225}{519} p_1 \Delta = \mathbf{\frac{75}{173} p_1 \Delta \approx 0.433526\, p_1 \Delta}!$$
   That derivation is **100% exact** — no linearization fudge needed once all $M$ arms' $0 - w_m^*$ feedback is included! And notice the net leakage onto unshocked arms is $w_{\text{sh}}^* + w_m^* = w_{\text{sh}}^* \big(1 - \frac{1}{1+c_m}\big) = \frac{c_m}{1+c_m} w_{\text{sh}}^* > 0$.

---

## 7. `Fixed-Share` / `Hedge` Log-Space Updates & Why Prediction Regret $\neq$ Routing Regret

### 7.1 Log-Space Mixture & Fixed-Share Update
Let $K$ independent experts output log-corrections $\delta_{t,k,m} \in [c_{\mathrm{lo}}, c_{\mathrm{hi}}]$ before arm selection. With weights $w_t \in \Delta_K$ (either global or per-model $w_{t,m} \in \Delta_K$), Path B forms the **log-opinion pool** (geometric mean in dollars):
$$\bar{\delta}_{t,m} = \sum_{k=1}^K w_{t,k,m}\, \delta_{t,k,m}, \qquad \hat{c}_{t,m}^{\text{eff}} = \hat{c}_{t,m} \exp(\bar{\delta}_{t,m}) = \prod_{k=1}^K \big(\hat{c}_{t,m} e^{\delta_{t,k,m}}\big)^{w_{t,k,m}}.$$
After choosing $m_t$ and observing receipt $c_t$, each expert's pre-selection prediction $\hat{c}_{t,k,m_t} = \hat{c}_{t,m_t} e^{\delta_{t,k,m_t}}$ is scored by clipped log-loss:
$$\ell_{t,k} = \min\!\Big(\big|\ln(c_t / \hat{c}_{t,k,m_t})\big|,\; B_z\Big) \in [0, B_z].$$
`Fixed-Share` (Herbster & Warmuth, 1998) updates weights in two steps:
1. **Hedge (entropic mirror descent) step:** $\tilde{w}_{t,k} = \frac{w_{t,k} \exp(-\eta_w \ell_{t,k})}{\sum_{j=1}^K w_{t,j} \exp(-\eta_w \ell_{t,j})}$.
   *(Equivalent to solving $\arg\min_{w \in \Delta_K} \{ \eta_w \langle w, \ell_t \rangle + \mathrm{KL}(w \,\|\, w_t) \}$.)*
2. **Uniform sharing step ($\alpha \in (0, 1)$):** $w_{t+1, k} = (1 - \alpha)\tilde{w}_{t,k} + \frac{\alpha}{K}$.

On any sequence of observed losses $\{\ell_t\}$ partitioned into $S$ regime segments (each best tracked by one expert $k_s^*$), Herbster & Warmuth (1998) prove **shifting prediction-loss regret** $O\!\big(\sqrt{S T \ln(KT/S)}\big)$ (or $O(S \ln(KT/S))$ with tuned $\eta_w$ for mixable losses).

### 7.2 Why Prediction-Loss Regret Does NOT Imply Routing-Policy Regret!
This is one of the deepest lessons of Path B (explaining why `Agg-FS-PerModel` achieved lower log-cost error yet failed to beat `EWMA-PM` or `BiCaR-Shared` in routing accuracy):
1. **Bandit Counterfactual Selection Bias:** `Fixed-Share` only observes $\ell_{t,k}$ on the **chosen arm** $m_t$. If the mixture under-prices or over-prices an unchosen arm $m \neq m_t$, no loss is observed on $m$, so weight tracking on $m_t$ can push $w_t$ toward an expert that happens to be accurate on `Tiny-LLM` while poorly calibrated on `Mid-LLM`/`Frontier-LLM`.
2. **Argmax Discontinuity Around the Dual Boundary:** Routing decisions are $m_t = \arg\max_m (\hat{q}_m - \lambda_t \hat{c}_{t,m}^{\text{eff}})$. Near decision boundaries, a tiny $0.05$-nat mixture lag or variance between `EWMA-PM` and `BiCaR-Shared` can flip discrete model choices completely, creating non-Lipschitz quality jumps even when average $|\ln(c/\hat{c})|$ shrinks.
3. **Closed-Loop Dual-Pacer Coupling:** Prediction regret treats $\{\ell_t\}$ as an oblivious sequence, but changing $c_{\mathrm{eff}}$ alters $m_t$, which alters $c_t$, which alters $\lambda_{t+1}$ and future query trajectories — violating obliviousness.
4. **Concave-Frontier Variance Tax (Proposition 3):** Mixing two estimators introduces transient weight-tracking oscillation in $\hat{c}^{\mathrm{eff}}$, increasing spend variance $\mathrm{Var}(B_t)$ and incurring $-\frac{\alpha_Q}{2}\mathrm{Var}(B_t)$ quality drag on non-dev `PB-1` (`-0.109 pp` vs `BiCaR-Shared`, `p = 0.0488`).

---

## 8. `StaleArmExplorer` Feasibility Equations

In [`exploration.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/exploration.py#L80-L161), `budget_aware_stale` overrides greedy arm $m_t^{\mathrm{greedy}}$ with candidate arm $m \neq m_t^{\mathrm{greedy}}$ only when all **ex-ante** feasibility conditions hold simultaneously ($t \ge t_{\mathrm{warm}} = 30$):

1. **Global Reserve Feasibility:**
   $$B_{\mathrm{rem}, t} > (n_{\mathrm{rem}, t} - 1)\,c_{\mathrm{fb}} + m_{\mathrm{res}}\,b \qquad (m_{\mathrm{res}} = 2.0).$$
2. **Cooldown & Pace Feasibility:**
   $$t - t_{\mathrm{last\_probe}} \ge g_{\min} \; (35), \qquad C_{\mathrm{cum}, t-1} \le (t + s_{\mathrm{pace}})\,b \; (s_{\mathrm{pace}} = 5.0).$$
3. **Cumulative Exploration Cap (Ex-Ante):**
   $$C_{\mathrm{probe}, t-1} < f_{\max} B \; (f_{\max} = 0.02), \qquad C_{\mathrm{probe}, t-1} + \hat{c}_{t, m}^{\mathrm{eff}} \le f_{\max} B.$$
4. **Candidate Staleness, Upside, & Single-Probe Cost Feasibility:**
   $$t - t_{\mathrm{last}, m} \ge \tau_{\mathrm{stale}} \; (100), \qquad \hat{q}_{t, m} - \hat{q}_{t, m^{\mathrm{greedy}}} > \Delta q_{\min} \; (0.03),$$
   $$\hat{c}_{t, m}^{\mathrm{eff}} \le \kappa_{\mathrm{probe}}\,b \; (\kappa_{\mathrm{probe}} = 12.0), \qquad B_{\mathrm{rem}, t} - \hat{c}_{t, m}^{\mathrm{eff}} \ge (n_{\mathrm{rem}, t} - 1)\,c_{\mathrm{fb}} + m_{\mathrm{res}}\,b.$$
5. **Selection Rule (`upside_stale`):** Among all feasible candidates (passing `aff_mask`), choose:
   $$m_t^{\mathrm{probe}} = \arg\max_m \Big[(t - t_{\mathrm{last}, m}) \cdot \max\!\big(\hat{q}_{t, m} - \hat{q}_{t, m^{\mathrm{greedy}}},\; 10^{-4}\big)\Big].$$

**Why it fails empirically outside dev-tuned rare-arm cuts:**
- On **non-cut streams**, probing consumes `1.1–2.6%` of budget $B$ on expensive unchosen arms (`probe_cost_cap = 12 * b`!), tightening $\lambda_t$ on remaining queries (**non-cut exploration tax**).
- Because condition (3) uses **ex-ante** $\hat{c}_{t, m}^{\mathrm{eff}}$, post-call heavy-tailed billing surprises still push **realized** `probe_cost_frac_B` up to `9.26%` (`PB1`), `4.07%` (`PB2`), `4.77%` (`PB3`), `4.30%` (`PB4`) vs the nominal `2.0%` cap.
- On fresh `PB-4` price-cut streams, un-probed `EWMA-PM` still rediscovers cuts faster on average (`306.9` steps) than `EWMA-BA-Explore` (`323.0` steps) because aggressive `upside_stale` probes spent budget on non-discounted expensive arms and raised $\lambda_t$.
