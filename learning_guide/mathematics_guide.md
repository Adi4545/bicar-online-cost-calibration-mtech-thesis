# BiCaR Mathematics Guide: Plain-English Notation, 3-Minute Whiteboard Proofs & Verified Numerical Walkthroughs

> **Purpose:** This guide turns every equation in [`validation/mathematical_foundations.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/validation/mathematical_foundations.md) into crystal-clear intuition and **3-minute whiteboard proofs** you can reproduce from memory during an M.Tech thesis viva. Every single numerical calculation in Sections 3 and 4 was verified directly by Python execution—never mental arithmetic.

---

## 1. Master Symbol Dictionary (Plain English)

Every symbol used in the paper, thesis, and codebase, grouped by role:

### 1.1 Portfolio, Queries & Predictors

| Symbol | Type / Domain | Plain-English Meaning | Code Variable |
| :--- | :--- | :--- | :--- |
| $\mathcal{M} = \{1,\dots,M\}$ | Finite set ($M \ge 2$) | Candidate LLM pool (e.g., $M=14$ in SPROUT, $M=11$ in RouterBench) | `ds.model_names`, `M` |
| $m_0$ | Index in $\mathcal{M}$ | Cheapest fallback model (lowest training mean cost) | `cheapest_idx` |
| $c_{\text{fb}}$ | $\mathbb{R}_{++}$ (USD) | Training mean cost of cheapest fallback model $m_0$ | `c_fallback` |
| $x_t \in \mathcal{X}$ | Prompt string | Incoming user prompt at round $t \in \{1,\dots,T\}$ | `ds.prompts[t]` |
| $T$ | $\mathbb{Z}_+$ | Stream length / horizon (standard default: $T = 1{,}500$; `T=5,000–6,000` for RLS stress) | `T` |
| $q_{t, m} = q_m(x_t)$ | $[0, 1]$ | True latent quality/accuracy of model $m$ on prompt $x_t$ (**never seen online**) | `stream.Q_true[t, m]` |
| $c_{t, m} = c_m(x_t)$ | $\mathbb{R}_{++}$ (USD) | True realized API dollar bill for model $m$ on prompt $x_t$ | `stream.C_true[t, m]` |
| $\hat{q}_m(x_t)$ | $[0, 1]$ | Ex-ante predicted quality computed *before* calling any LLM | `stream.Q_hat[t, m]` |
| $\hat{c}_m(x_t)$ | $\mathbb{R}_{++}$ (USD) | Ex-ante predicted dollar cost computed *before* calling any LLM | `stream.C_hat[t, m]` |
| $m_t \in \mathcal{M}$ | Chosen action | Model selected by the router at step $t$ | `chosen[t]`, `m_t` |
| $c_t := c_{t, m_t}$ | $\mathbb{R}_{++}$ (USD) | Realized API invoice observed *after* calling model $m_t$ (sole online feedback!) | `c_t`, `c_real[t]` |
| $\mathcal{F}_{t-1}$ | $\sigma$-algebra | Online history observed before step $t$: $\{(x_s, m_s, c_{s, m_s})\}_{s < t}$ (zero $q_s$!) | Causal loop state |

### 1.2 Budget, Duality & Cost-Shift Geometry

| Symbol | Type / Domain | Plain-English Meaning | Code Variable |
| :--- | :--- | :--- | :--- |
| $b > 0$ | USD / query | Target average dollar budget per query ($B = Tb$ total horizon budget) | `target_b`, `total_budget` |
| $b_s := \max(b, 10^{-6})$ | USD / query | Numerically safe budget scale used to make dual step size $\eta$ dimensionless | `scale_b` |
| $\Delta_M$ | Probability simplex | Set of randomized routing distributions $\{p \in \mathbb{R}_+^M : \sum_m p_m = 1\}$ | Fractional LP primal |
| $\mathrm{OPT}(b)$, $Q^*(b)$ | $[0, 1]$ | Optimal quality-budget frontier (finite-sample LP / population LP) | `solve_offline_lp_oracle` |
| $\lambda \ge 0$, $\lambda^*$ | Quality / USD | Scalar dual shadow price (exchange rate: minimum quality gain worth \$1) | `lam`, `lambda_star` |
| $g(\lambda; b)$ | Convex 1D function | Exact dual objective: $\lambda b + \frac{1}{T}\sum_t \max_m(q_{t,m} - \lambda c_{t,m})$ | `dual_obj` |
| $\eta > 0$ | Dimensionless | Dual pacer step size (`0.02` for `pd_base`/`pathwise`, `0.05` for `ema`) | `eta` |
| $\rho_m(x)$ | $\mathbb{R}_{++}$ | Multiplicative billing-ratio field: $\rho_m(x) := c_m(x) / \hat{c}_m(x)$ | `C_true / C_hat` |
| $\delta_m(x)$ | $\mathbb{R}$ | True log-billing residual: $\delta_m(x) := \ln \rho_m(x) = \ln(c_m(x) / \hat{c}_m(x))$ | `y_raw` |
| $\Delta_{\text{Lag}}(x, m; \lambda^*)$ | $\mathbb{R}_+$ | Pointwise KKT vertical gap below the optimal supporting hyperplane of slope $\lambda^*$ | Lemma 1 |
| $r_{i \to j}^{\text{true}}(x), r_{i \to j}^{\text{hat}}(x)$ | Quality / USD | True vs. perceived marginal quality-per-dollar of upgrading from model $i$ to model $j$ | Theorem 1 / 2a |
| $\pi_{\text{OOD}} \in [0, 1]$ | Fraction | Mixture probability of out-of-distribution prompts in the stream | `pi_ood` |
| $\lambda_{\text{ID}}^*$, $\lambda_{\text{mix}}$ | Quality / USD | Optimal shadow price on pure ID vs. inflated shadow price on mixed ID+OOD stream | Proposition 2 |
| $L_{\text{starve}}$ | $[0, 1]$ | Cross-query ID starvation quality loss: $Q_{\text{ID}}(\lambda_{\text{ID}}^*) - Q_{\text{ID}}(\lambda_{\text{mix}})$ | Proposition 2 |

### 1.3 `BiCaR-Hier` & Bounded-Gram Estimator

| Symbol | Type / Domain | Plain-English Meaning | Code Variable |
| :--- | :--- | :--- | :--- |
| $\phi(x_t) \in [-5, 5]^d$ | $\mathbb{R}^{18}$ | Standardized, clipped prompt context (10 surface cues + top-8 SVD; col 3 = `non_ascii_ratio`) | `X_ctx[t]` (`bicar_ctx`) |
| $\psi_t = [1, \phi(x_t)^\top]^\top$ | $\mathbb{R}^p$ ($p=19$) | Augmented shared context vector (intercept + 18 features); $\|\psi_t\|_2 \le R_{\text{sh}} = \sqrt{451}$ | `psi` |
| $\psi_{m, t} = [1, \phi_3(x_t)]^\top$ | $\mathbb{R}^{p_m}$ ($p_m=2$) | Compact per-model context (intercept + standardized `non_ascii_ratio`); $\|\psi_{m,t}\|_2 \le \sqrt{26}$ | `psi_m` |
| $y_t^{\text{bill}}$ | $[-B_y, B_y]$ | Clipped online log-billing residual: $\mathrm{clip}(\ln(c_t / \hat{c}_{m_t}(x_t)), -3.0, 3.0)$ | `y_r` (`clip_y=3.0`) |
| $\gamma_{\text{sh}}, \gamma_m \in (0, 1)$ | Decay factors | Exponential forgetting factors (`0.992` shared, `0.985` per-model) | `gamma_sh`, `gamma_m` |
| $\mu_{\text{sh}}, \mu_m > 0$ | Ridge anchors | Undecayed Tikhonov regularization anchors (`30.0` shared, `15.0` per-model) | `reg_sh`, `reg_m` |
| $A_{\text{sh}}, b_{\text{sh}}, w_{\text{sh}}$ | $\mathbb{R}^{p\times p}, \mathbb{R}^p, \mathbb{R}^p$ | Shared exponentially-weighted Gram matrix, target vector, and weight vector | `A_sh`, `b_sh`, `w_sh` |
| $A_m, b_m, w_m$ | $\mathbb{R}^{p_m\times p_m}, \mathbb{R}^{p_m}, \mathbb{R}^{p_m}$ | Per-model Gram matrix, target vector, and weight vector for model $m$ | `A_m[m]`, `b_m[m]`, `w_m[m]` |
| $\hat{\delta}_{t, m}$ | $[-2.2, 2.5]$ | Clipped hierarchical log-cost correction: $\mathrm{clip}(w_{\text{sh}}^\top\psi_t + w_m^\top\psi_{m,t}, -2.2, 2.5)$ | `tot_corr` |
| $\tilde{c}_{t, m} = \hat{c}_{t, m}^{\text{eff}}$ | $\mathbb{R}_{++}$ (USD) | Calibrated ex-ante cost fed into the pacer: $\hat{c}_m(x_t)\exp(\hat{\delta}_{t,m})$ | `c_eff` |
| $P_t$ | $\mathbb{R}^{p\times p}$ | Inverse precision (covariance) matrix in standard unregularized RLS ablation | `P_rls_sh`, `P_rls_m` |

---

## 2. Gentle 3-Minute Whiteboard Derivations (1 Flagship Theorem + 1 Observation + Propositions 1–5)

Each proof below is distilled to the exact **4–5 logical steps** you can write cleanly on a whiteboard in under 3 minutes without getting bogged down in measure-theoretic boilerplate.

---

### Warm-Up: Proposition 1 (Why One Scalar $\lambda$ Solves Offline Routing)

**Goal:** Show $\mathrm{OPT}(b) = \min_{\lambda \ge 0} \left[\lambda b + \frac{1}{T}\sum_{t=1}^T \max_{m \in \mathcal{M}} (q_{t,m} - \lambda c_{t,m})\right]$.

**3-Minute Whiteboard Script:**
1. **Write the Primal LP:** Choose routing probabilities $p_t \in \Delta_M$ per query to maximize $\frac{1}{T}\sum_t \sum_m p_{t,m} q_{t,m}$ subject to $\frac{1}{T}\sum_t \sum_m p_{t,m} c_{t,m} \le b$.
2. **Introduce ONE dual multiplier $\lambda \ge 0$** for the single budget constraint and regroup terms:
   $$\mathcal{L}(\{p_t\}, \lambda) = \lambda b + \frac{1}{T}\sum_{t=1}^T \sum_{m=1}^M p_{t,m}\big(q_{t,m} - \lambda c_{t,m}\big).$$
3. **Maximize over $p_t \in \Delta_M$:** The sum decouples across every query $t$! The best probability distribution over $m$ puts 100% weight on the largest entry:
   $$\max_{\{p_t \in \Delta_M\}} \mathcal{L}(\{p_t\}, \lambda) = \lambda b + \frac{1}{T}\sum_{t=1}^T \max_{m \in \mathcal{M}}\big(q_{t,m} - \lambda c_{t,m}\big) =: g(\lambda; b).$$
4. **Invoke Strong LP Duality:** Because the primal is a feasible bounded linear program (for $b \ge c_{\min}$), $\mathrm{OPT}(b) = \min_{\lambda \ge 0} g(\lambda; b)$. Moreover, because there is only **1** coupling budget constraint across $T$ simplex blocks, an optimal basic feasible solution is deterministic on at least $T - 1$ queries ($O(1/T)$ integrality gap). $\blacksquare$

---

### Observation 1: Uniform Cost-Shift Scalar Invariance

**Intuition:** If every model's bill triples ($\rho_m(x) \equiv 3$), changing your exchange rate from $\lambda^*$ to $3\lambda^*$ produces the **exact same decision on every single prompt**.

**Statement:** Assume $\hat{q}_m = q_m$ and uniform shift $c_m(x) = \kappa \hat{c}_m(x)$ with constant $\kappa > 0$. Setting $\tilde{\lambda} = \kappa \lambda^*$ gives identical argmax choices and **zero** asymptotic KKT regret.

**3-Minute Whiteboard Script:**
1. **Algebraic Identity (1 line!):** For every query $x$ and every model $m$, substitute $\tilde{\lambda} = \kappa \lambda^*$:
   $$q_m(x) - \tilde{\lambda}\,\hat{c}_m(x) = q_m(x) - (\kappa \lambda^*)\hat{c}_m(x) = q_m(x) - \lambda^*\big(\kappa\hat{c}_m(x)\big) = q_m(x) - \lambda^* c_m(x).$$
   Because the score is identical for every $m$, the $\arg\max_m$ set is 100% unchanged!
2. **Dual Function Scaling:** Define the uncalibrated dual $\tilde{g}(\lambda; b) := \lambda(b/\kappa) + \mathbb{E}_x[\max_m(q_m(x) - \lambda\hat{c}_m(x))]$. Plugging in $\lambda = \kappa u$ immediately yields $\tilde{g}(\kappa u; b) = g(u; b)$, so $\tilde{\lambda} = \kappa\lambda^*$ minimizes $\tilde{g}$.
3. **Why Online Pacers Find $\tilde{\lambda}$ Automatically:** By Danskin's theorem, the expected realized-cost feedback $c_t - b$ used by `PD-Base` is:
   $$\mathbb{E}\big[c_m(x) - b\big] = \kappa\,\mathbb{E}\big[\hat{c}_m(x)\big] - b = \kappa\left(\mathbb{E}\big[\hat{c}_m(x)\big] - \frac{b}{\kappa}\right) \in -\kappa\,\partial_\lambda \tilde{g}(\lambda; b).$$
   It points in the **exact** negative subgradient direction of $\tilde{g}$ (just scaled by $\kappa > 0$), so `PD-Base` converges straight to $\tilde{\lambda} = \kappa \lambda^*$ with $\Delta Q_{\text{KKT}} = 0$. $\blacksquare$

> **Viva Punchline:** This proves why we do *not* claim BiCaR wins on `RouterBench 0-shot -> 5-shot` (where all 11 models scale almost identically by `4.87x–4.94x`, only `1.43%` dispersion)—scalar pacing already handles uniform shifts!

---

### Theorem 1: Heterogeneous Cost-Shift KKT Impossibility

**Intuition:** True KKT optimality wants a **2D multiplier field** $\lambda^* \rho_m(x)$ multiplying $\hat{c}_m(x)$, whereas any scalar pacer only controls **one single number** $\lambda$. If one group of prompts needs $\lambda \le \tau_{\text{low}}$ to upgrade correctly, and another group needs $\lambda \ge \tau_{\text{high}} > \tau_{\text{low}}$ to avoid overspending, **every** $\lambda \in [0, \infty)$ fails on at least one of the two groups!

**3-Minute Whiteboard Script:**
1. **Step 1 — Prove Lemma 1 (Exact KKT Regret Identity, 3 lines):** Start from strong duality $Q^*(b) = \lambda^* b + \mathbb{E}_x[\max_k(q_k - \lambda^* c_k)]$. Subtract $\mathbb{E}[\langle \pi, q \rangle]$ and add-and-subtract $\lambda^* \mathbb{E}[\langle \pi, c \rangle]$:
   $$Q^*(b) - \mathbb{E}_x[\langle \pi(x), q(x) \rangle] = \underbrace{\lambda^*\big(b - \mathbb{E}[\langle \pi, c \rangle]\big)}_{\ge 0\text{ (budget slack)}} + \underbrace{\mathbb{E}_x\!\left[\sum_{m=1}^M \pi_m(x)\,\Delta_{\text{Lag}}(x, m; \lambda^*)\right]}_{\ge 0\text{ (vertical gap below KKT tangent line)}},$$
   where $\Delta_{\text{Lag}}(x, m; \lambda^*) := \max_k(q_k - \lambda^* c_k) - (q_m - \lambda^* c_m) \ge 0$.
2. **Step 2 — Define the Active-Boundary Conflict ($\tau_{\text{low}} < \tau_{\text{high}}$):** Recall the perceived efficiency chord $r_{i\to j}^{\text{hat}}(x) := \frac{q_j - q_i}{\hat{c}_j - \hat{c}_i} = \bar{\rho}_{ij}(x) r_{i\to j}^{\text{true}}(x)$. Under heterogeneous $\rho_m(x)$, two positive-probability regions arise with KKT margin $\ge \varepsilon > 0$:
   - **Region $\mathcal{S}_{\text{low}}$ (e.g., ID queries with $\rho = 1$):** Model $j$ is KKT-optimal, yet perceived efficiency $r_{i\to j}^{\text{hat}}(x) \le \tau_{\text{low}}$.
   - **Region $\mathcal{S}_{\text{high}}$ (e.g., underpriced OOD queries with $\rho = 4$):** Model $i'$ is KKT-optimal, yet perceived efficiency $r_{i'\to j'}^{\text{hat}}(x) \ge \tau_{\text{high}} > \tau_{\text{low}}$.
3. **Step 3 — Split the Real Line $\lambda \in [0, \infty)$ into Two Exhaustive Cases:**
   - **If $\lambda > \tau_{\text{low}}$:** On every $x \in \mathcal{S}_{\text{low}}$, $(q_i - \lambda \hat{c}_i) - (q_j - \lambda \hat{c}_j) = (\hat{c}_j - \hat{c}_i)(\lambda - r_{i\to j}^{\text{hat}}) > 0$. So model $j$ loses to $i$! Hence $\Delta_{\text{Lag}} \ge \varepsilon$ on all of $\mathcal{S}_{\text{low}}$, giving regret $\ge \varepsilon\,\mathcal{P}(\mathcal{S}_{\text{low}})$.
   - **If $\lambda \le \tau_{\text{low}} < \tau_{\text{high}}$:** On every $x \in \mathcal{S}_{\text{high}}$, $(q_{j'} - \lambda \hat{c}_{j'}) - (q_{i'} - \lambda \hat{c}_{i'}) = (\hat{c}_{j'} - \hat{c}_{i'})(r_{i'\to j'}^{\text{hat}} - \lambda) > 0$. So model $i'$ loses to $j'$! Hence $\Delta_{\text{Lag}} \ge \varepsilon$ on all of $\mathcal{S}_{\text{high}}$, giving regret $\ge \varepsilon\,\mathcal{P}(\mathcal{S}_{\text{high}})$.
4. **Step 4 — Uniform Bound & Extension to ALL Adaptive Pacers (Fubini):** Combining both cases, for **every** scalar $\lambda \ge 0$:
   $$\mathbb{E}_x\big[\Delta_{\text{Lag}}(x, m_{\text{uncal}}(x; \lambda); \lambda^*)\big] \ge \varepsilon\,\min\{\mathcal{P}(\mathcal{S}_{\text{low}}), \mathcal{P}(\mathcal{S}_{\text{high}})\} > 0.$$
   For **any** online adaptive pacer $\{\lambda_t\}$ on an i.i.d. stream, $\lambda_t$ depends only on $\mathcal{F}_{t-1}$, so $\lambda_t \perp x_t$. Integrating that uniform lower bound over the empirical distribution $\nu$ of $\{\lambda_t\}$ via Fubini's theorem yields the **exact same strictly positive regret lower bound**! $\blacksquare$

> **Viva Punchline:** No clever step size $\eta$, EMA filter, or Pathwise curve can escape Theorem 1—the bottleneck is *dimension* (trying to approximate a 2D field $\lambda^* \rho_m(x)$ with a 1D scalar $\lambda_t$).

---

### Proposition 2: Cross-Query ID Starvation Externality

**Intuition:** Because ID and OOD queries share **one** dollar wallet $B = Tb$, when OOD queries silently overspend ($\rho_{\text{OOD}} > 1$), the pacer has no choice except to jack up $\lambda_{\text{mix}} > \lambda_{\text{ID}}^*$—which kills upgrades on well-calibrated **ID** queries!

**3-Minute Whiteboard Script:**
1. **Step 1 — Prove Spend Is Non-Increasing in $\lambda$ (Revealed Preference, 2 lines):** Take $\lambda_2 > \lambda_1 \ge 0$ with optimal choices $a_1, a_2$ for query $x$. By optimality of each at its own $\lambda$:
   $$q_{a_1} - \lambda_1 \hat{c}_{a_1} \ge q_{a_2} - \lambda_1 \hat{c}_{a_2} \quad\text{and}\quad q_{a_2} - \lambda_2 \hat{c}_{a_2} \ge q_{a_1} - \lambda_2 \hat{c}_{a_1}.$$
   Add both inequalities: $(\lambda_2 - \lambda_1)(\hat{c}_{a_1} - \hat{c}_{a_2}) \ge 0 \implies \hat{c}_{a_1} \ge \hat{c}_{a_2}$. Under cost-order preservation, $c_{a_1} \ge c_{a_2}$, so expected spend $\bar{c}_{\text{mix}}(\lambda)$ is non-increasing in $\lambda$.
2. **Step 2 — Prove Shadow-Price Inflation ($\lambda_{\text{mix}} > \lambda_{\text{ID}}^*$):** At the pure-ID price $\lambda_{\text{ID}}^*$, ID spends exactly $b$, while underpriced OOD spends $\bar{c}_{\text{OOD}}(\lambda_{\text{ID}}^*) > b$:
   $$\bar{c}_{\text{mix}}(\lambda_{\text{ID}}^*) = (1 - \pi_{\text{OOD}})b + \pi_{\text{OOD}}\bar{c}_{\text{OOD}}(\lambda_{\text{ID}}^*) > b.$$
   Since $\bar{c}_{\text{mix}}(\lambda)$ is non-increasing, every $\lambda \le \lambda_{\text{ID}}^*$ violates the budget! Hence any feasible $\lambda_{\text{mix}}$ **must** satisfy $\lambda_{\text{mix}} > \lambda_{\text{ID}}^*$.
3. **Step 3 — Revealed-Preference Sandwich on ID Queries:** For any ID query $x$, let $m_1$ be chosen at $\lambda_{\text{ID}}^*$ and $m_2$ at $\lambda_{\text{mix}}$. Rearranging the two revealed-preference inequalities above gives the exact sandwich:
   $$\lambda_{\text{ID}}^*\big(\hat{c}_{m_1}(x) - \hat{c}_{m_2}(x)\big) \;\le\; q_{m_1}(x) - q_{m_2}(x) \;\le\; \lambda_{\text{mix}}\big(\hat{c}_{m_1}(x) - \hat{c}_{m_2}(x)\big).$$
4. **Step 4 — Take ID Expectation:** Every downgraded ID query ($\hat{c}_{m_1} > \hat{c}_{m_2}$) has efficiency $r(x) = \frac{q_{m_1}-q_{m_2}}{\hat{c}_{m_1}-\hat{c}_{m_2}} \in [\lambda_{\text{ID}}^*, \lambda_{\text{mix}}]$ and loses at least $\lambda_{\text{ID}}^* \delta_{\min}$ quality! Taking $\mathbb{E}_{\text{ID}}[\cdot]$ gives:
   $$L_{\text{starve}} = Q_{\text{ID}}(\lambda_{\text{ID}}^*) - Q_{\text{ID}}(\lambda_{\text{mix}}) \ge \lambda_{\text{ID}}^*\,\delta_{\min}\,\mathbb{P}_{\text{ID}}\!\big(r(x) \in [\lambda_{\text{ID}}^*, \lambda_{\text{mix}})\big). \qquad \blacksquare$$

> **Viva Punchline (Budget-Accounting Corollary):** When the mixed budget clears with equality, $\bar{c}_{\text{ID}}(\lambda_{\text{mix}}) = b - \frac{\pi_{\text{OOD}}}{1-\pi_{\text{OOD}}}(\bar{c}_{\text{OOD}}(\lambda_{\text{mix}}) - b) < b$. Every extra dollar leaked by unpriced OOD calls is literally stolen out of ID queries' budget!

---

### Proposition 3: Concavity of $Q^*(b)$ & Bang-Bang Jensen Loss

**Intuition:** The quality-vs-budget curve $Q^*(b)$ bends downward (diminishing returns: the first penny buys huge accuracy gains; the last penny buys tiny gains). Alternating wildly between spending \$0.001 and \$0.009 averages \$0.005 in cost, but yields **strictly less** quality than steadily spending \$0.005!

**3-Minute Whiteboard Script:**
1. **Step 1 — Prove $Q^*(b)$ Is Concave (3 lines!):** Let $\pi^{(1)}$ achieve $Q^*(b_1)$ and $\pi^{(2)}$ achieve $Q^*(b_2)$. For any $\alpha \in [0, 1]$, form the mixed policy $\pi^{(\alpha)} = \alpha\pi^{(1)} + (1-\alpha)\pi^{(2)}$.
   - Feasibility: $\mathbb{E}[\langle \pi^{(\alpha)}, c \rangle] = \alpha\mathbb{E}[\langle\pi^{(1)}, c\rangle] + (1-\alpha)\mathbb{E}[\langle\pi^{(2)}, c\rangle] \le \alpha b_1 + (1-\alpha)b_2$.
   - Optimality of $Q^*$: $Q^*(\alpha b_1 + (1-\alpha)b_2) \ge \mathbb{E}[\langle\pi^{(\alpha)}, q\rangle] = \alpha Q^*(b_1) + (1-\alpha)Q^*(b_2)$. Hence $Q^*$ is concave!
2. **Step 2 — Apply Jensen's Inequality:** Given random shadow price $\lambda_t$ with conditional expected spend $B_t = \mathbb{E}[c_{m(\lambda_t)} \mid \lambda_t]$ and mean $\bar{b} = \mathbb{E}[B_t] \le b$:
   $$\mathbb{E}\big[Q(\lambda_t)\big] \;\stackrel{\text{opt of }Q^*}{\le}\; \mathbb{E}\big[Q^*(B_t)\big] \;\stackrel{\text{Jensen}}{\le}\; Q^*\big(\mathbb{E}[B_t]\big) = Q^*(\bar{b}) \;\stackrel{\text{monotone}}{\le}\; Q^*(b).$$
3. **Step 3 — Variance Penalty (Strong Concavity):** If $Q^*$ is $\mu_Q$-strongly concave around $\bar{b}$ with supergradient $\lambda^*(\bar{b})$, then $Q^*(B_t) \le Q^*(\bar{b}) + \lambda^*(\bar{b})(B_t - \bar{b}) - \frac{\mu_Q}{2}(B_t - \bar{b})^2$. Taking expectations (note $\mathbb{E}[B_t - \bar{b}] = 0$) gives:
   $$Q^*(\bar{b}) - \mathbb{E}[Q(\lambda_t)] \;\ge\; \frac{\mu_Q}{2}\,\mathrm{Var}(B_t). \qquad \blacksquare$$

> **Viva Punchline:** This explains why large step sizes (e.g., $\eta = 0.25$) fail under heavy-tailed LLM costs—they blow up $\mathrm{Var}(B_t)$ via bang-bang oscillation—and why BiCaR uses conservative $\eta = 0.02$ while letting Bounded-Gram absorb cost shocks smoothly.

---

### Proposition 4: Bounded-Gram Spectral Stability vs. Unbounded RLS Divergence

**Intuition:** Standard forgetting-factor RLS exponentially forgets its initial regularizer ($\gamma^t P_0^{-1} \to 0$), so any unexcited coordinate (like `non_ascii_ratio` during 1,000 English queries) loses all regularization and its covariance blows up as $\gamma^{-t}$! Bounded-Gram keeps the ridge term $\mu I_p$ **outside** the exponential decay, permanently locking $\lambda_{\min} \ge \mu$.

**3-Minute Whiteboard Script:**
1. **Unroll the Recurrences:** Starting from $A_0 = 0, b_0 = 0$:
   $$A_t = \gamma A_{t-1} + \psi_t\psi_t^\top = \sum_{s=1}^t \gamma^{t-s}\psi_s\psi_s^\top, \qquad b_t = \gamma b_{t-1} + y_t\psi_t = \sum_{s=1}^t \gamma^{t-s} y_s \psi_s.$$
2. **Lower-Bound the Smallest Eigenvalue (Rayleigh-Ritz):** Because $v^\top A_t v = \sum_{s=1}^t \gamma^{t-s}(\psi_s^\top v)^2 \ge 0$, $A_t$ is symmetric positive semidefinite ($A_t \succeq 0$). Thus for every unit vector $\|v\|_2 = 1$:
   $$v^\top (A_t + \mu I_p) v = v^\top A_t v + \mu \ge \mu \implies \lambda_{\min}(A_t + \mu I_p) \ge \mu \implies \big\|(A_t + \mu I_p)^{-1}\big\|_2 \le \frac{1}{\mu}.$$
3. **Upper-Bound $\|b_t\|_2$ (Geometric Series):** Since $|y_s| \le B_y$ and $\|\psi_s\|_2 \le R$, the triangle inequality gives:
   $$\|b_t\|_2 \le \sum_{s=1}^t \gamma^{t-s} |y_s|\,\|\psi_s\|_2 \le B_y R \sum_{k=0}^{t-1} \gamma^k = B_y R\frac{1-\gamma^t}{1-\gamma} < \frac{B_y R}{1-\gamma}.$$
4. **Combine for Uniform Weight-Norm & Condition-Number Bounds:**
   $$\|w_t\|_2 = \big\|(A_t + \mu I_p)^{-1} b_t\big\|_2 \le \frac{1}{\mu}\|b_t\|_2 < \frac{B_y R}{\mu(1-\gamma)}, \qquad \kappa_2(A_t + \mu I_p) < 1 + \frac{R^2}{\mu(1-\gamma)}.$$
5. **Contrast with Standard RLS (Sherman-Morrison, 2 lines):** By induction via Sherman-Morrison, standard RLS satisfies $P_t^{-1} = \gamma^t P_0^{-1} + A_t$. For any unexcited direction $v \perp \mathrm{span}\{\psi_1,\dots,\psi_t\}$, $A_t v = 0$, so under $P_0 = \alpha_0 I_p$:
   $$P_t^{-1} v = \gamma^t \alpha_0^{-1} v \implies P_t v = \gamma^{-t} \alpha_0 v \implies v^\top P_t v = \alpha_0 \|v\|_2^2\,\gamma^{-t} \xrightarrow{t\to\infty} +\infty! \qquad \blacksquare$$

> **Viva Rigor Note (`mathematical_foundations.md` Section 9.4):** If an examiner asks whether Proposition 4's exact $\|w_t\|_2$ envelope applies verbatim to coupled Gauss-Seidel `BiCaR-Hier`, answer cleanly: *"Parts 1–2 (spectral conditioning $\lambda_{\min} \ge \mu$ and condition number) hold unconditionally for ALL modes including `hier`; the closed-form weight-norm bound holds verbatim for standalone `shared`/`per_model` (or if cross-residuals are re-clipped to $[-B_y, B_y]$), and in production `hier` we also clip output corrections to $[-2.2, 2.5]$ and track `max_w_sh_norm` directly."* Examiners LOVE that level of honesty!

---

## 3. `[Illustrative Teaching Example]` Hand-Worked 3-Step / 3-Model Walkthrough (`PD-Base` vs. `BiCaR-Hier`)

> **Transparency Tag:** `[Illustrative Teaching Example]` — All numbers below were computed and verified via Python (`numpy.linalg.solve`) using the exact `run_bicar_policy` equations from [`src/routing/bicar.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/bicar.py#L151-L241). For 3-step hand readability, we use $2$-dimensional contexts $\psi = \psi_m = [1, \phi]^\top$ and scaled teaching anchors ($\mu_{\text{sh}} = 10.0, \mu_m = 1.0, \gamma_{\text{sh}} = 0.99, \gamma_m = 0.98$, preserving the stronger-shared / nimbler-per-model hierarchy of production `reg_sh=30, reg_m=15`).

### 3.1 Setup: 3 Models, 1 Silent `5x` Price Hike, 3 Incoming Prompts

- **Models:**
  - **Model A** (Cheap weak): $\hat{c}_A = \$0.001$ (unshocked).
  - **Model B** (Mid sweet-spot): $\hat{c}_B = \$0.004$, **just suffered a silent `5x` API price hike** so its true invoice is now **$c_B = \$0.020$**!
  - **Model C** (Strong runner-up): unshocked ($c_C = \hat{c}_C$).
- **Budget & Pacer:** Target per-query budget $b = \$0.005$ ($b_s = 0.005$), initial shadow price $\lambda_1 = 50.0$ quality/\$, step size $\eta = 0.05$. Thus the exact normalized dual step (`src/routing/bicar.py:232`) is:
  $$\Delta \lambda_t = \frac{\eta}{b_s}\cdot\frac{c_t - b}{b_s} = \frac{0.05}{0.005}\cdot\frac{c_t - 0.005}{0.005} = 10 \cdot \frac{c_t - 0.005}{0.005}.$$
- **3-Prompt Stream:**

| Step | Prompt Type | Context $\psi = [1, \phi]^\top$ | Quality $q = [q_A, q_B, q_C]$ | Stale $\hat{c}$ (USD) | True Invoice $c$ (USD) | Key Feature |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **$t=1$** | Hard prompt $x_1$ | $[1, 1]^\top$ | $[0.35,\; 0.85,\; 0.84]$ | $[0.001,\; 0.004,\; 0.005]$ | $[0.001,\; \mathbf{0.020},\; 0.005]$ | Model B looks best on stale $\hat{c}$, actually `5x` overpriced! |
| **$t=2$** | Hard prompt $x_2$ | $[1, 1]^\top$ | $[0.35,\; 0.85,\; 0.84]$ | $[0.001,\; 0.004,\; 0.005]$ | $[0.001,\; \mathbf{0.020},\; 0.005]$ | Tests whether router learned from Step 1 invoice! |
| **$t=3$** | ID prompt $x_3$ | $[1, 0]^\top$ | $[0.50,\; 0.62,\; 0.80]$ | $[0.001,\; 0.004,\; 0.004]$ | $[0.001,\; \mathbf{0.020},\; 0.004]$ | Upgrading $A \to C$ has efficiency $r = \frac{0.80 - 0.50}{0.004 - 0.001} = \mathbf{100.0}$ quality/\$! |

---

### 3.2 Side-by-Side Execution: `PD-Base` (Blind) vs. `BiCaR-Hier` (Calibrated)

#### Step $t = 1$ (Hard prompt $x_1$, $\psi_1 = [1, 1]^\top$)

Both routers start cold ($w_{\text{sh}} = 0, w_m = 0, \lambda_1 = 50.0$) and see identical stale costs $\hat{c} = [0.001, 0.004, 0.005]$:
- Scores $q - 50\hat{c}$:
  - Model A: $0.35 - 50(0.001) = 0.3000$
  - **Model B: $0.85 - 50(0.004) = \mathbf{0.6500}$** (selected by both!)
  - Model C: $0.84 - 50(0.005) = 0.5900$
- **Realized outcome:** Both invoke **Model B**, obtain $q_1 = 0.85$, and receive the shocked invoice **$c_1 = \$0.020$** (`4x` target budget!).
- **Dual shadow-price update (bit-identical for both):**
  $$\Delta\lambda_1 = 10 \cdot \frac{0.020 - 0.005}{0.005} = +30.0 \quad\Longrightarrow\quad \lambda_2 = 50.0 + 30.0 = \mathbf{80.0}.$$
- **What `PD-Base` does next:** *Nothing!* It throws away the fact that Model B's invoice was `5x` higher than predicted.
- **What `BiCaR-Hier` does next (by hand using $2 \times 2$ matrix inverse $\begin{bmatrix}a & b\\b & a\end{bmatrix}^{-1} = \frac{1}{a^2-b^2}\begin{bmatrix}a & -b\\-b & a\end{bmatrix}$):**
  1. **Label-free log-billing residual:**
     $$y_1^{\text{bill}} = \ln\!\left(\frac{0.020}{0.004}\right) = \ln(5) = \mathbf{+1.609438}.$$
  2. **Shared Bounded-Gram update ($\mu_{\text{sh}} = 10$, $\psi_1 \psi_1^\top = \begin{bmatrix}1 & 1\\1 & 1\end{bmatrix}$):**
     $$A_{\text{sh}} + 10 I_2 = \begin{bmatrix} 11 & 1 \\ 1 & 11 \end{bmatrix}, \quad \det = 121 - 1 = 120, \quad b_{\text{sh}} = \begin{bmatrix} 1.609438 \\ 1.609438 \end{bmatrix},$$
     $$w_{\text{sh}} = \frac{1}{120}\begin{bmatrix} 11 & -1 \\ -1 & 11 \end{bmatrix}\begin{bmatrix} 1.609438 \\ 1.609438 \end{bmatrix} = \frac{10}{120}\begin{bmatrix} 1.609438 \\ 1.609438 \end{bmatrix} = \begin{bmatrix} \mathbf{0.134120} \\ \mathbf{0.134120} \end{bmatrix}.$$
  3. **Per-Model B Bounded-Gram update ($\mu_m = 1$, remaining residual after shared prediction):**
     $$\text{rem\_y} = y_1^{\text{bill}} - \psi_1^\top w_{\text{sh}} = 1.609438 - (0.134120 + 0.134120) = \mathbf{+1.341198},$$
     $$A_B + 1 I_2 = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}, \quad \det = 4 - 1 = 3, \quad b_B = \begin{bmatrix} 1.341198 \\ 1.341198 \end{bmatrix},$$
     $$w_B = \frac{1}{3}\begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}\begin{bmatrix} 1.341198 \\ 1.341198 \end{bmatrix} = \frac{1}{3}\begin{bmatrix} 1.341198 \\ 1.341198 \end{bmatrix} = \begin{bmatrix} \mathbf{0.447066} \\ \mathbf{0.447066} \end{bmatrix}.$$

---

#### Step $t = 2$ (Hard prompt $x_2$, $\psi_2 = [1, 1]^\top$)

- **`PD-Base` ($\lambda_2 = 80.0$, blind stale $\hat{c} = [0.001, 0.004, 0.005]$):**
  - Scores: `A = 0.2700`, **`B = 0.5300`**, `C = 0.4400`.
  - **Disaster:** `PD-Base` picks **Model B AGAIN**! It pays **another `$0.020`**, and its dual spikes again:
    $$\Delta\lambda_2 = +30.0 \quad\Longrightarrow\quad \lambda_3^{\text{PD}} = 80.0 + 30.0 = \mathbf{110.0}!$$

- **`BiCaR-Hier` ($\lambda_2 = 80.0$, recalibrated $\tilde{c}_m = \hat{c}_m \exp(w_{\text{sh}}^\top\psi_2 + w_m^\top\psi_{m,2})$):**
  - Shared log-shift: $w_{\text{sh}}^\top [1, 1]^\top = +0.268240$.
  - Per-model log-shifts: $w_A^\top\psi_2 = 0$, **$w_B^\top\psi_2 = +0.894132$**, $w_C^\top\psi_2 = 0$.
  - Calibrated costs:
    - $\tilde{c}_A = 0.001 \cdot e^{0.268240} = \$0.001308$
    - **$\tilde{c}_B = 0.004 \cdot e^{0.268240 + 0.894132} = 0.004 \cdot e^{1.162372} = \mathbf{\$0.012790}$** (immediately flagged as **$3.20\times$ pricier**!)
    - $\tilde{c}_C = 0.005 \cdot e^{0.268240} = \$0.006538$
  - Calibrated Lagrangian scores ($q - 80\,\tilde{c}$):
    - Model A: $0.35 - 80(0.001308) = 0.245387$
    - Model B: $0.85 - 80(0.012790) = \mathbf{-0.173203}$ (eliminated!)
    - **Model C: $0.84 - 80(0.006538) = \mathbf{+0.316936}$** (smooth switch to Model C!)
  - **Realized outcome:** `BiCaR-Hier` routes to **Model C**, achieves **$q_2 = 0.84$**, and pays exact budget **$c_2 = \$0.005$**!
  - **Dual update:** $\Delta\lambda_2 = 10 \cdot \frac{0.005 - 0.005}{0.005} = 0.0 \implies \lambda_3^{\text{BiCaR}} = \mathbf{80.0}$ (stays calm!).
  - **Bounded-Gram update on Model C ($y_2^{\text{bill}} = \ln(0.005/0.005) = 0.0$):**
    - Shared: $A_{\text{sh}} + 10 I_2 = \begin{bmatrix} 11.99 & 1.99 \\ 1.99 & 11.99 \end{bmatrix}$ ($\det = 139.80$), $b_{\text{sh}} = 0.99 \cdot [1.609438, 1.609438]^\top = [1.593344, 1.593344]^\top \implies w_{\text{sh}} = [0.113973, 0.113973]^\top$ (observing unshocked Model C shrinks the shared shift!).
    - Model C: $\text{rem\_y} = 0 - 0.227946 = -0.227946$, $A_C + I_2 = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$ ($\det = 3$) $\implies w_C = [-0.075982, -0.075982]^\top$ (explicitly marks Model C as cheaper than the shared trend!).

---

#### Step $t = 3$ (ID Prompt $x_3$, $\psi_3 = [1, 0]^\top$, $A \to C$ worth $100.0$ quality/\$)

- **`PD-Base` (arrives with inflated $\lambda_3^{\text{PD}} = 110.0 > 100.0$):**
  - Scores $q - 110\hat{c}$:
    - **Model A: $0.50 - 110(0.001) = \mathbf{0.3900}$** (selected!)
    - Model B: $0.62 - 110(0.004) = 0.1800$
    - Model C: $0.80 - 110(0.004) = 0.3600$
  - **Proposition 2 ID Starvation in Action:** Because Model B's uncalibrated overspend spiked $\lambda$ to `110.0`, `PD-Base` **starves** the well-calibrated ID prompt $x_3$ onto weak **Model A** ($q_3 = \mathbf{0.50}$, losing **`-30 pp`**!).

- **`BiCaR-Hier` (arrives with calm $\lambda_3^{\text{BiCaR}} = 80.0 < 100.0$):**
  - Shared correction on $\psi_3 = [1, 0]^\top$: $w_{\text{sh}, 0} = +0.113973$.
  - Per-model corrections on $\psi_{m, 3} = [1, 0]^\top$: $[0,\; +0.447066,\; -0.075982]$.
  - Calibrated costs: $\tilde{c}_A = \$0.001121$, $\tilde{c}_B = \$0.007010$, **$\tilde{c}_C = \$0.004155$** (spot-on near true `$0.004`!).
  - Calibrated scores $q - 80\,\tilde{c}$:
    - Model A: $0.50 - 80(0.001121) = 0.410342$
    - Model B: $0.62 - 80(0.007010) = 0.059202$
    - **Model C: $0.80 - 80(0.004155) = \mathbf{0.467609}$** (wins cleanly!)
  - **Realized outcome:** `BiCaR-Hier` serves ID prompt $x_3$ on **Model C** ($q_3 = \mathbf{0.80}$, $c_3 = \$0.004$, under budget!), smoothly reducing $\lambda_4 = 78.0$.

### 3.3 3-Step Summary Table (`[Illustrative Teaching Example]`, Python-Verified)

| Policy | Step 1 Choice ($q, c$) | Step 2 Choice ($q, c$) | Step 3 ID Choice ($q, c$) | Mean Quality | Total Spend (vs. `$0.015` budget) | ID Starvation? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PD-Base`** (Blind) | B (`0.85`, `$0.020`) | B (`0.85`, `$0.020`) | **A (`0.50`, `$0.001`)** | `0.7333` | `$0.0410` (`2.73x`) | **YES (`-30 pp` on $x_3$!)** |
| **`BiCaR-Hier`** | B (`0.85`, `$0.020`) | **C (`0.84`, `$0.005`)** | **C (`0.80`, `$0.004`)** | **`0.8300` (`+9.67 pp`)** | **`$0.0290` (`-29.3%` cost)** | **ZERO starvation!** |

---

## 4. `[Illustrative Teaching Example]` $2 \times 2$ Matrix Comparison: Unbounded RLS vs. Bounded-Gram Ridge

This Python-verified $2 \times 2$ comparison shows **exactly** why naive forgetting-factor RLS blows up on sparse text features (like `non_ascii_ratio`) while Bounded-Gram stays rock-solid forever.

### 4.1 Setup
- **Parameters:** $\gamma = 0.99$, Bounded-Gram anchor $\mu = 15.0$ (exact production `reg_m`), RLS initial covariance $P_0 = 0.25 I_2$ (exact `P_rls_sh` scale in `src/routing/bicar.py:122`).
- **Idle Feature Regime ($t = 1, \dots, 1{,}000$):** 1,000 pure-ASCII English ID prompts arrive with $\psi_t = [1, 0]^\top$ and calibrated residual $y_t = 0.0$. Coordinate 0 (intercept) is excited every step; **Coordinate 1 (`non_ascii_ratio`) is completely idle (`0.0`)**.
- **First Sparse Feature Activation ($t = 1{,}001$):** A single noisy CJK prompt arrives with $\psi_{1001} = [1, 1]^\top$ and $y_{1001} = +0.5$.

### 4.2 Exact Matrix Evolution (Python-Verified)

Because $\psi_t = [1, 0]^\top$ for $t = 1, \dots, 1{,}000$, both matrices stay purely diagonal!
- **Unbounded RLS:** $P_t[1, 1] = \frac{P_{t-1}[1, 1]}{\gamma} = 0.25 \cdot (0.99)^{-t}$ (**exponential explosion!**).
- **Bounded-Gram:** $(A_t + \mu I_2) = \mathrm{diag}\!\left(\frac{1 - 0.99^t}{0.01} + 15,\; \mathbf{15.0}\right)$ (**eigenvalue permanently locked at $\lambda_{\min} = 15.0$!**).

| Step $t$ | Unbounded RLS $P_t$ | RLS Unexcited Variance $P_t[1, 1]$ | Bounded-Gram $(A_t + \mu I_2)$ | Bounded-Gram $\lambda_{\min}$ | Bounded-Gram $\|(A_t + \mu I_2)^{-1}\|_2$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$t = 0$** | $\mathrm{diag}(0.2500,\; 0.2500)$ | `0.2500` ($1.0\times$) | $\mathrm{diag}(15.000,\; 15.000)$ | `15.0000` | `0.066667` |
| **$t = 1$** | $\mathrm{diag}(0.2016,\; 0.2525)$ | `0.2525` ($1.01\times$) | $\mathrm{diag}(16.000,\; 15.000)$ | `15.0000` | `0.066667` |
| **$t = 2$** | $\mathrm{diag}(0.1692,\; 0.2551)$ | `0.2551` ($1.02\times$) | $\mathrm{diag}(16.990,\; 15.000)$ | `15.0000` | `0.066667` |
| **$t = 100$** | $\mathrm{diag}(0.0154,\; 0.6830)$ | `0.6830` ($2.73\times$) | $\mathrm{diag}(78.397,\; 15.000)$ | `15.0000` | `0.066667` |
| **$t = 1{,}000$** | $\mathrm{diag}(0.0100,\; \mathbf{5790.89})$ | **`5,790.89`** (**`23,164x`!**) | $\mathrm{diag}(114.996,\; \mathbf{15.000})$ | **`15.0000`** | **`0.066667`** |

### 4.3 What Happens on Step $t = 1{,}001$ When Coordinate 1 Finally Fires ($\psi = [1, 1]^\top, y = +0.5$)?

- **Unbounded RLS (Catastrophic Overfitting):**
  - Kalman gain: $g_{1001} = \frac{P_{1000}\psi}{0.99 + \psi^\top P_{1000}\psi} = \frac{[0.0100,\; 5790.89]^\top}{0.99 + 5790.90} = \mathbf{[0.000002,\; 0.999827]^\top}$!
  - Weight jump: $w_{\text{RLS}, 1001} = \mathbf{[+0.000001,\; +0.499914]^\top}$.
  - **Diagnosis:** Because $P_{1000}[1, 1] = 5{,}790.89 \gg \gamma$, RLS assigns **`99.98%` trust to a SINGLE noisy sample**—zero shrinkage! If that single CJK prompt had a random `+2.5` residual, RLS immediately extrapolates $e^{+2.5} \approx 12.2\times$ onto every subsequent CJK prompt!

- **Bounded-Gram Ridge (Smooth Empirical-Bayes Shrinkage):**
  - Regularized Gram matrix & RHS:
    $$A_{1001} + 15 I_2 = \begin{bmatrix} 114.9957 & 1.0 \\ 1.0 & 16.0 \end{bmatrix}, \qquad b_{1001} = \begin{bmatrix} 0.5 \\ 0.5 \end{bmatrix}.$$
  - Exact solve: $w_{\text{BG}, 1001} = \mathbf{[+0.004078,\; +0.030995]^\top}$ (smooth `1/16` shrinkage on a single point; converges smoothly as more CJK evidence arrives!).

---

## 5. Exact Observed Monte Carlo Theorem Verification (`hijacking_theory.py`)

Alongside the hand-worked examples above, [`src/theory/hijacking_theory.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/theory/hijacking_theory.py#L41-L122) verifies Observation 1, Theorem 1, Proposition 2, and Proposition 4 numerically on `40,000` Monte Carlo queries (`seed=42`, `[OBSERVED]`):

| Theorem | Observed Metric (`verify_bicar_theorems_numerically`) | Exact Value `[OBSERVED]` | Mathematical Check |
| :--- | :--- | ---: | :--- |
| **Obs. 1** | `thm1a_uniform_kkt_gap` ($\rho \equiv 3.0$) | `0.000000000000` | Exact zero KKT gap |
| **Obs. 1** | `thm1a_lambda_scale_ratio` ($\tilde{\lambda}/\lambda^*$) | `3.000000000000` | Exact $\kappa = 3.0$ scaling |
| **Thm. 1** | `thm1b_het_kkt_gap` (ID=`1x`, OOD=`[1, 1.5, 4]`) | `+0.020668945934` | Strictly positive `+2.07 pp` even with oracle $Q_{\text{true}}$! |
| **Prop. 2** | `thm2a_lam_idonly` $\to$ `thm2a_lam_het_uncalibrated` | `0.3160` $\to$ `0.4277` | `+35.36%` shadow-price inflation |
| **Prop. 2** | `thm2a_id_starvation_uncalibrated` | `0.046692177353` | `-4.67 pp` pure ID quality loss |
| **Prop. 2** | `thm2a_id_recovery_by_calibration` | `+0.061488120932` | `+6.15 pp` ID recovery (exceeds pure-ID baseline!) |
| **Prop. 4** | `thm3_bounded_gram_max_norm` vs. upper bound | `0.4385` vs. `30.6186` | `69.8x` below $\frac{B_y R}{\mu(1-\gamma)} = 12.5\sqrt{6}$ |
| **Prop. 4** | `thm3_unbounded_rls_max_eig_after_1000` | `5790.891275897701` | Matches $0.25 \cdot 0.99^{-1000}$ to 15 digits! |


---

## Worked Whiteboard Example 5: Exact Gauss–Seidel Leakage Calculation (`EWMA-PM` vs. `BiCaR-Hier`)

Suppose an LLM gateway has reached warm steady state ($K_0 \gg 1$ visits with zero residual), and suddenly **Model 1** raises its API price **$5\times$** ($\Delta = \ln 5 = 1.6094$ nats), while **Model 2** stays unchanged ($\Delta_2 = 0$). Model 1 is visited with probability $p_1 = 0.25$.

### Step 1: Compare Warm-Start Response After $k = 1$ and $k = 10$ Visits
Using the exact response formula $f(k; \gamma, \mu) = \frac{1 - \gamma^k}{1 + (1-\gamma)\mu}$:
- **`EWMA-PM` ($\gamma = 0.95, \mu = 2.0$):**
  - Denominator: $1 + (0.05)(2.0) = 1.10$. Half-life $= \frac{\ln 2}{|\ln 0.95|} = 13.51$ visits.
  - At $k = 1$: $f(1) = \frac{0.05}{1.10} = 4.55\%$ ($\hat{\delta}_1 = 0.0732$ nats).
  - At $k = 10$: $f(10) = \frac{1 - 0.95^{10}}{1.10} = \frac{0.4013}{1.10} = 36.48\%$ ($\hat{\delta}_1 - \hat{\delta}_2 = \mathbf{0.5871}$ nats).
- **`BiCaR-Hier` Per-Model Block ($\gamma_m = 0.985, \mu_m = 15.0$):**
  - Denominator: $1 + (0.015)(15.0) = 1.225$. Half-life $= \frac{\ln 2}{|\ln 0.985|} = 45.86$ visits (**`3.40x` slower**).
  - At $k = 1$: uncoupled $f(1) = \frac{0.015}{1.225} = 1.22\%$; coupled relative separation $\hat{\delta}_1 - \hat{\delta}_2 = 0.01958$ nats (**`3.74x` smaller than EWMA-PM's `0.07316` nats!**).
  - At $k = 10$: coupled relative separation $= \mathbf{0.1832}$ nats (**`3.20x` slower than EWMA-PM!**).

### Step 2: Derive the Exact Steady-State Shared-Intercept Leakage $w_{\mathrm{sh}}^*$
With exact code constants $c_{\mathrm{sh}} = (1 - 0.992)\cdot 30 = 0.24$ and $c_m = (1 - 0.985)\cdot 15 = 0.225$, the coupled Gauss–Seidel fixed point obeys:
$$w_{\mathrm{sh}}^* = \frac{c_m}{(1 + c_{\mathrm{sh}})(1 + c_m) - 1}\, p_1 \Delta = \frac{0.225}{1.24 \times 1.225 - 1}\, p_1 \Delta = \frac{0.225}{0.519}\, p_1 \Delta = \frac{75}{173}\, p_1 \Delta \approx \mathbf{0.4335\, p_1 \Delta}.$$
For $p_1 = 0.25$ and $\Delta = 1.6094$, in steady state $w_{\mathrm{sh}}^* \approx +0.1744$ nats (and at $k=30$ visits in the sequential trace, $w_{\mathrm{sh},0} = +0.2122$ nats $\implies e^{0.2122} = +23.6\%$ fake cost inflation broadcast onto every unshocked model!). Also corroborated numerically in single-thread `Diag 6` (`T=6,000`): even Joseph-form unregularized RLS loses float64 SPD once $\lambda_{\max}(P)$ hits $1.246\times 10^{15}$ ($\lambda_{\min} = -354.4$, $\|w\|_2 = 76{,}655.5$), while `UnbRLS(clip/unclip)` crashes `-8.71 / -12.13 pp` ($\lambda_{\min}=-1.076\times 10^5$, `1,304` overflows; vs. multi-thread BLAS `-2.45` to `-13.78 pp`, $\lambda_{\min}=-4.58\times 10^5$), whereas `Chol-Reg-RLS` (`0.38347`) and Discounted-Gram `BiCaR-Hier-Clip` (`0.38467`) remain unconditionally anchored ($\lambda_{\max}(P_{\text{BG}}) \le 1/\mu_{\text{sh}} = 0.0333$ and $\lambda_{\min}(A_t + \mu_{\text{sh}} I) \ge 30.0$).

---

## Worked Whiteboard Example 6: Proposition 5 Single-Call Budget Breach (`AutoBench-2026-10`)

- Suppose a stream runs for $T = 400$ queries at tight target budget $b = \$0.001648$/query, so total stream budget is **$B = T b = \$0.659$**.
- At step $t = 350$, remaining budget is $B_{\text{rem}} = \$0.070$. The router's ex-ante predictor estimates `Gpt-5.6-sol` will cost $\hat{c} = \$0.045 < 1.15 \times \$0.070$, so the soft reserve guard allows the call.
- After dispatch, `Gpt-5.6-sol` enters a massive Chain-of-Thought loop and returns an invoice of **`$0.523`** (**`79.4%` of the entire 400-query budget in ONE call!**).
- Realized cumulative spend jumps instantly from `$0.589` to `$1.112`, yielding **$B_{\text{spent}}/B = 1.112 / 0.659 = \mathbf{1.686\times}$**—even if the router falls back to the cheapest arm for every remaining query! This concrete arithmetic proves Proposition 5 immediately on a viva whiteboard.
