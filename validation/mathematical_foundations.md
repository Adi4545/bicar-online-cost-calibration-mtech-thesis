# Mathematical Foundations: Heterogeneous Cost-Shift Blindness, KKT Impossibility, and Online Billing Calibration Trade-Offs

**Project:** *Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength*  
**Protocol Version:** `1.0_FROZEN` + `Prospective Multi-Benchmark Protocol` (`state/experimental_protocol.json`, `rescue/prospective_protocol.json`, `rescue_v3/v3_diagnostics_summary.json`, `rescue/omega_inf_diagnostics/diagnostics_summary.json`)  
**Source Verification Modules:** `src/theory/hijacking_theory.py`, `src/routing/bicar.py`, `src/routing/baselines.py`, `src/routing/policies.py`, `src/features/featurizer.py`, `src/models/predictors.py`, `rescue/test_rls_failure_regime.py`, `rescue_v3/run_v3_diagnostics_and_stats.py`, `rescue/run_omega_inf_diagnostics.py`

---

## Executive Summary of Theoretical Contributions

This monograph establishes the complete, viva-defensible mathematical foundations of label-free online multi-LLM routing under cumulative dollar budgets. Following the independent novelty and rigor audit, formal results are consolidated honestly into **1 Flagship Theorem, 1 Observation, and 5 Propositions**—retaining our novel KKT Impossibility framework as **Theorem 1**, stating Discounted-Gram ridge stability as **Proposition 4** (plus **Corollary 4.1** on RLS wind-up) with explicit credit to classical discounted-ridge / adaptive-control prior art (Russac et al., NeurIPS 2019; Salgado et al., 1988; Lai & Bernstein, IEEE TAC 2024; Horita et al., 2004), adding **Proposition 5** (Ex-Ante Hard-Cap Impossibility under heavy-tailed post-call billing), and deriving the exact closed-form Gauss-Seidel intercept leakage ($w_{\mathrm{sh}}^* = \frac{75}{173} p_1 \Delta \approx 0.4335 p_1 \Delta$) that explains why lightweight `EWMA-PM` beats coupled `BiCaR-Hier-Clip` on model-specific tariff shocks.

| Result | Core Mathematical Statement | Practical Routing Consequence |
| :--- | :--- | :--- |
| **Proposition 1** | Exact 1D convex Lagrangian dual of finite LP `OPT(b)` (attained at finite $\lambda \ge \lambda_{\mathrm{crit}}$) and population $Q^*(b)$ under Slater's condition, with $O(1/T)$ deterministic integrality gap. | Reduces global constrained routing over $T$ queries cleanly to pointwise argmax $q_m(x) - \lambda c_m(x)$ + 1D dual search. |
| **Observation 1** | Uniform cost shift ($\rho_m(x) \equiv \kappa > 0$) preserves pointwise Lagrangian argmax under $\tilde{\lambda} = \kappa \lambda^*$ with zero asymptotic KKT regret (for a.e. unique maximizer & $\tilde{\lambda} < \lambda_{\max}$). | Scalar pacers (`pd_base`, `ema`, `pathwise`) automatically absorb uniform length shifts (e.g., RouterBench $0\to 5$-shot at $4.87\times\text{–}4.94\times$ across $26{,}802$ aligned pairs). |
| **Theorem 1** *(Flagship)* | *(Incl. Lemma 1)* Heterogeneous cost shift across active Pareto decision boundaries implies **strictly positive** asymptotic KKT regret $\Delta Q_{\text{KKT}} > 0$ for every static scalar $\lambda \ge 0$ and every i.i.d.-stream adaptive scalar trajectory ($\lambda_t \perp x_t$, valid cleanly in interleaved regime $L \ll 1/\eta = 50$). | No scalar pacer hyperparameter cures cross-domain (interleaved $L \ll 1/\eta$) or within-block cross-model (API shock / CJK tokenizer) billing miscalibration. |
| **Proposition 2** | Whenever $\rho_{\text{OOD}} \neq \rho_{\text{ID}}$ on a mixed stream, calibrated KKT $\lambda^*$ lies strictly between $\alpha_{\text{ID}}$ and $\alpha_{\text{OOD}}$, proving **both** ID starvation ($\rho_{\text{OOD}} > \rho_{\text{ID}}$) and OOD starvation ($\rho_{\text{OOD}} < \rho_{\text{ID}}$) against mixed $\lambda^*$. | Explains ID starvation on code/math (`MBPP`, `GSM8K`) and symmetric OOD starvation on terse-answer/CJK domains (`RAGBench`, `MMLU-Pro`, `Chinese-Eval`, `MATH`). |
| **Proposition 3** | Concavity of $Q^*(b)$ and Jensen inequality $\mathbb{E}[Q(\lambda_t)] \le Q^*(\bar{b}) \le Q^*(b)$ on stationary i.i.d. streams ($x_t \perp \lambda_t$). | Explains bang-bang dual loss at large $\eta$ and establishes the empirical $\eta \le 0.02$ operating rule. |
| **Proposition 4** *(Credits Russac 2019; Salgado 1988; Lai & Bernstein 2024)* | Discounted Bounded-Gram ridge guarantees $\lambda_{\min}(A_t + \mu I_p) \ge \mu$ unconditionally; with 1-line cross-residual clipping (`BiCaR-Hier-Clip`, zero-cost soundness closure), $\|w_t\|_2 < \frac{B_y R}{\mu(1-\gamma)}$ holds unconditionally for both coupled blocks; textbook forgetting-factor RLS grows as $\gamma^{-t}$ along dormant features, losing float64 SPD at $T = 5{,}000\text{–}6{,}000$. | Classical stability property that prevents the real-data RouterBench `T=5000–6000` RLS collapse (`-2.45` to `-5.84 pp` clipped, `-13.78 pp` unclipped) while keeping $\|w\|_2 \le 0.47$. |
| **Proposition 5** *(Ex-Ante Cap Impossibility)* | **Ex-Ante Hard-Cap Impossibility:** Whenever realized post-call cost $c_t$ is revealed ex-post and heavy-tailed ($\sup c_t > \epsilon B$), no ex-ante routing policy without provider-side `max_tokens` caps or prepaid stops can guarantee $B_{\text{spent}} \le B$ almost surely. | Refutes strict hard-cap claims; explains verified single-call tail breaches (`1.084x` S2A, `1.106x` S2B, `1.686x` AutoBench from a single `$0.523 = 79.4% B` call, `1.023x` even for oracle `TrueC-PD`). |

---

## 1. Formal Problem Formulation

### 1.1 Online Hard-Budget Multi-LLM Routing Setting

Consider a finite portfolio of $M \ge 2$ candidate large language models indexed by $\mathcal{M} = \{1, \dots, M\}$, together with a designated cheapest fallback model $m_0 := \arg\min_{m \in \mathcal{M}} \bar{c}_m^{\text{prior}}$ (`cheapest_idx`), whose in-distribution training mean cost is $c_{\text{fb}} := \bar{c}_{m_0}^{\text{prior}} > 0$.

Over a finite horizon $T \ge 1$, an online router processes a sequence of incoming prompts $(x_1, x_2, \dots, x_T) \in \mathcal{X}^T$ drawn from an unknown, possibly non-stationary mixture of an in-distribution (ID) domain $\mathcal{P}_{\text{ID}}$ and out-of-distribution (OOD) shift regimes $\mathcal{P}_{\text{OOD}}$ (or under mid-stream API price shocks). Each query-model pair $(x_t, m)$ has:

- **Latent true quality** $q_{t, m} := q_m(x_t) \in [0, 1]$ (`stream.Q_true[t, m]`), and
- **True realized billing cost** $c_{t, m} := c_m(x_t) > 0$ (`stream.C_true[t, m]`), determined jointly by API token pricing, prompt tokenization, and stochastic generated response length.

### 1.2 Ex-Ante Predictors and Multiplicative Billing-Ratio Field

Prior to deployment, a featurizer (`PromptFeaturizer` in `src/features/featurizer.py`) and multi-output regression predictors (`ExAnteRoutingPredictors` in `src/models/predictors.py`) are fit strictly on deduplicated training data $\mathcal{D}_{\text{ID,train}}$, producing two strictly ex-ante estimates for every incoming query $x \in \mathcal{X}$ and model $m \in \mathcal{M}$:

1. **Ex-ante quality predictor:** $\hat{q}_m(x) \in [0, 1]$ (`stream.Q_hat[t, m]`).
2. **Ex-ante cost predictor:** $\hat{c}_m(x) > 0$ (`stream.C_hat[t, m]`), obtained via log-cost regression with clipped Duan smearing ($\in [0.5, 3.0]$) strictly from prompt features, with zero access to realized test costs.

We represent the discrepancy between realized billing and ex-ante cost predictions via the strictly positive **multiplicative billing-ratio field** $\rho_m(x)$ and corresponding **log-billing residual** $\delta_m(x)$:

$$\rho_m(x) := \frac{c_m(x)}{\hat{c}_m(x)} > 0 \quad \Longleftrightarrow \quad c_m(x) = \rho_m(x)\,\hat{c}_m(x), \qquad \delta_m(x) := \log \rho_m(x) = \log\!\left(\frac{c_m(x)}{\hat{c}_m(x)}\right).$$

When $\rho_m(x) > 1$, the ex-ante predictor underestimates realized billing cost (e.g., CJK tokenizer inflation, longer OOD chain-of-thought generations, or unannounced API price hikes); when $\rho_m(x) < 1$, it overestimates realized billing cost.

### 1.3 Strict Label-Free Online Information Structure

Define the online interaction history (filtration) prior to step $t$ as

$$\mathcal{F}_{t-1} := \sigma\!\big(\{(x_s, m_s, c_{s, m_s})\}_{s=1}^{t-1}\big), \qquad \mathcal{F}_0 := \{\emptyset, \Omega\}.$$

At each round $t \in \{1, \dots, T\}$:

1. The router observes prompt $x_t$ and computes ex-ante quantities $\hat{q}(x_t) \in [0, 1]^M$, $\hat{c}(x_t) \in \mathbb{R}_{++}^M$, and compact context features $\phi(x_t) \in [-5, 5]^d$ ($d = 18$).
2. The router selects an action $m_t \in \mathcal{M}$ measurably with respect to $\sigma(\mathcal{F}_{t-1}, x_t)$.
3. After invoking model $m_t$, the API returns the response together with the exact **realized billing cost** $c_t := c_{t, m_t}$.
4. **Zero online correctness labels & bandit billing observability:** The realized correctness label $y_t^{\text{qual}} := q_{t, m_t}$ is **never observed online** by any label-free policy. Counterfactual costs $\{c_{t, m}\}_{m \neq m_t}$ of unchosen models are likewise unobserved.

### 1.4 Hard Budget Constraint and Exact Lagrangian Dual LP Upper Bound `OPT(b)`

Given a target per-query budget $b > 0$ (total horizon budget $B = T b$), an online policy seeks to maximize average realized quality $\frac{1}{T} \sum_{t=1}^T q_{t, m_t}$ subject to the cumulative spend constraint $\frac{1}{T} \sum_{t=1}^T c_{t, m_t} \le b$.

To benchmark all online policies against an exact clairvoyant information-theoretic limit, define the **Offline Fractional Linear Program** over per-query routing distributions $p_t \in \Delta_M := \{p \in \mathbb{R}_+^M : \sum_{m=1}^M p_m = 1\}$:

$$\mathrm{OPT}(b) := \max_{\{p_t \in \Delta_M\}_{t=1}^T} \left\{ \frac{1}{T} \sum_{t=1}^T \sum_{m=1}^M p_{t, m}\, q_{t, m} \;\middle|\; \frac{1}{T} \sum_{t=1}^T \sum_{m=1}^M p_{t, m}\, c_{t, m} \le b \right\}.$$

Let $c_{\min} := \frac{1}{T} \sum_{t=1}^T \min_{m \in \mathcal{M}} c_{t, m}$ and $c_{\max}^{\text{opt}} := \frac{1}{T} \sum_{t=1}^T c_{t, m_t^{\text{max}}}$ where $m_t^{\text{max}} \in \arg\max_m q_{t, m}$ (breaking ties in favor of lowest cost).

**Proposition 1 (Exact 1D Convex Lagrangian Dual Representation of `OPT(b)`).**  
*For any $b \ge c_{\min}$, the fractional LP $\mathrm{OPT}(b)$ is feasible and satisfies strong duality:*

$$\mathrm{OPT}(b) = \min_{\lambda \ge 0} g(\lambda; b), \qquad g(\lambda; b) := \lambda b + \frac{1}{T} \sum_{t=1}^T \max_{m \in \mathcal{M}} \big(q_{t, m} - \lambda c_{t, m}\big).$$

*Proof.* Forming the Lagrangian over $p_t \in \Delta_M$ with scalar dual multiplier $\lambda \ge 0$ for the single budget inequality:

$$\mathcal{L}(\{p_t\}, \lambda) = \frac{1}{T}\sum_{t=1}^T \sum_{m=1}^M p_{t, m} q_{t, m} + \lambda\left(b - \frac{1}{T}\sum_{t=1}^T \sum_{m=1}^M p_{t, m} c_{t, m}\right) = \lambda b + \frac{1}{T}\sum_{t=1}^T \sum_{m=1}^M p_{t, m}\big(q_{t, m} - \lambda c_{t, m}\big).$$

Maximizing $\mathcal{L}(\{p_t\}, \lambda)$ over the compact simplex product $\Delta_M^T$ decouples across $t$ and attains its maximum at extreme points, yielding $\max_{\{p_t \in \Delta_M\}} \mathcal{L}(\{p_t\}, \lambda) = g(\lambda; b)$. Because the primal LP has bounded feasible simplex constraints, strong duality holds for all $b \ge c_{\min}$, and even at $b = c_{\min}$ every finite $\lambda \ge \lambda_{\text{crit}} := \max_{t,m: c_{t,m} > c_{t,\min}} \frac{q_{t,m} - q_{t,\min}}{c_{t,m} - c_{t,\min}} < \infty$ attains $g(\lambda; c_{\min}) = \mathrm{OPT}(c_{\min})$ (with $\lambda^* = 0$ for $b \ge c_{\max}^{\text{opt}}$). Note: `solve_offline_lp_oracle` breaks exact binary ties deterministically by model index, leaving the dual objective exact while returning `target_b` as nominal cost when $\lambda^*=0$. Furthermore, $g(\lambda; b)$ is the sum of an affine term and a finite average of pointwise maxima of affine functions in $\lambda$, hence convex and piecewise-linear in $\lambda$. $\square$

This exact dual formula is implemented in `solve_offline_lp_oracle` (`src/routing/policies.py`, lines 135–175) via coarse log-$\lambda$ bracketing followed by bounded Brent minimization. Because the primal LP has only $1$ scalar coupling constraint across $T$ simplex blocks, an optimal basic feasible solution is deterministic on at least $T - 1$ of the $T$ queries, so the deterministic integrality gap is at most $O(1/T)$.

For asymptotic analysis on a query distribution $x \sim \mathcal{P}$, we work with the corresponding **population fractional LP** and its exact dual under Slater's condition $b > \mathbb{E}_x[\min_m c_m(x)]$:

$$Q^*(b) := \max_{\pi: \mathcal{X} \to \Delta_M} \Big\{\mathbb{E}_x\big[\langle \pi(x), q(x) \rangle\big] \;\Big|\; \mathbb{E}_x\big[\langle \pi(x), c(x) \rangle\big] \le b\Big\} = \inf_{\lambda \ge 0} \Big\{\lambda b + \mathbb{E}_x\Big[\max_{m \in \mathcal{M}}\big(q_m(x) - \lambda c_m(x)\big)\Big]\Big\}.$$

**KKT Optimality Conditions:** A feasible randomized policy $\pi^*$ and dual shadow price $\lambda^* \ge 0$ solve $Q^*(b)$ if and only if:
1. *(Pointwise Lagrangian Maximality)* $\mathrm{supp}(\pi^*(x)) \subseteq \arg\max_{m \in \mathcal{M}} \{q_m(x) - \lambda^* c_m(x)\}$ for $\mathcal{P}$-a.e. $x$;
2. *(Primal Feasibility)* $\mathbb{E}_x[\langle \pi^*(x), c(x) \rangle] \le b$;
3. *(Complementary Slackness)* $\lambda^* \ge 0$ and $\lambda^*\big(b - \mathbb{E}_x[\langle \pi^*(x), c(x) \rangle]\big) = 0$.

---

## 2. Observation 1: Uniform Cost-Shift Scalar Invariance

Before proving the impossibility of scalar pacing under heterogeneous shift, we note why *uniform* cost shifts are algebraically benign—an elementary rescaling observation that explains our empirical negative control on RouterBench 0-shot $\to$ 5-shot ($4.87\times\text{–}4.94\times$ uniform cost inflation across all 11 LLMs over $26{,}802$ deduplicated aligned pairs).

**Observation 1 (Uniform Cost-Shift Scalar Invariance).**  
*Assume accurate ex-ante quality predictions ($\hat{q}_m(x) = q_m(x)$), a $\mathcal{P}$-a.e. unique Lagrangian maximizer at $\lambda^*$, non-saturating dual ceiling ($\tilde{\lambda} < \lambda_{\max}$), and a globally uniform multiplicative billing shift*

$$\rho_m(x) \equiv \kappa > 0 \qquad \forall x \in \mathcal{X},\; \forall m \in \mathcal{M} \quad \big(\text{i.e., } c_m(x) = \kappa\,\hat{c}_m(x)\big).$$

*Let $b > \kappa\,\mathbb{E}_x[\min_m \hat{c}_m(x)]$ and let $\lambda^* \ge 0$ be an optimal KKT dual shadow price for the true realized-cost problem $Q^*(b)$. Define the rescaled scalar multiplier $\tilde{\lambda} := \kappa \lambda^* \ge 0$. Then:*

1. *(Exact Argmax Invariance)* *For every $x \in \mathcal{X}$, the uncalibrated Lagrangian maximizer set at $\tilde{\lambda}$ coincides identically with the KKT-optimal maximizer set at $\lambda^*$:*
   $$\arg\max_{m \in \mathcal{M}} \big\{q_m(x) - \tilde{\lambda}\,\hat{c}_m(x)\big\} = \arg\max_{m \in \mathcal{M}} \big\{q_m(x) - \lambda^*\,c_m(x)\big\}.$$
2. *(Exact Dual Equivalence)* *The uncalibrated dual function $\tilde{g}(\lambda; b) := \lambda (b/\kappa) + \mathbb{E}_x[\max_m (q_m(x) - \lambda \hat{c}_m(x))]$ satisfies $\tilde{g}(\kappa \lambda; b) = g(\lambda; b)$ for all $\lambda \ge 0$, and attains its minimum at $\tilde{\lambda} = \kappa \lambda^*$.*
3. *(Zero Asymptotic KKT Gap)* *Any budget-clearing uncalibrated scalar pacer driven by realized billing feedback $c_t - b$ whose dual iterate tracks the unique stationary point $\tilde{\lambda} = \kappa \lambda^*$ incurs **zero asymptotic KKT regret**:*
   $$\Delta Q_{\text{KKT}}^{\text{unif}} := Q^*(b) - Q_{\text{uncal}}(\tilde{\lambda}; b) = 0.$$

*Proof.*  
**(1) Pointwise algebraic identity.** Substituting $\tilde{\lambda} = \kappa \lambda^*$ and $c_m(x) = \kappa \hat{c}_m(x)$, for every $x \in \mathcal{X}$ and every $m \in \mathcal{M}$:

$$q_m(x) - \tilde{\lambda}\,\hat{c}_m(x) = q_m(x) - (\kappa \lambda^*)\,\hat{c}_m(x) = q_m(x) - \lambda^*\big(\kappa\,\hat{c}_m(x)\big) = q_m(x) - \lambda^*\,c_m(x).$$

Because the objective value is pointwise identical across all $m \in \mathcal{M}$ for every $x$, the maximizer sets coincide identically: $\mathcal{M}_{\text{uncal}}(x; \tilde{\lambda}) = \mathcal{M}^*(x; \lambda^*)$.

**(2) Dual equivalence.** For any $\lambda \ge 0$,

$$\tilde{g}(\kappa \lambda; b) = (\kappa \lambda)\frac{b}{\kappa} + \mathbb{E}_x\!\left[\max_{m \in \mathcal{M}} \big(q_m(x) - \kappa \lambda \hat{c}_m(x)\big)\right] = \lambda b + \mathbb{E}_x\!\left[\max_{m \in \mathcal{M}} \big(q_m(x) - \lambda c_m(x)\big)\right] = g(\lambda; b).$$

Since $\kappa > 0$ is a bijective positive rescaling of $[0, \infty)$, $\tilde{\lambda} = \kappa \lambda^*$ minimizes $\tilde{g}(\cdot; b)$ if and only if $\lambda^*$ minimizes $g(\cdot; b)$, with identical optimal dual value $\tilde{g}(\tilde{\lambda}; b) = g(\lambda^*; b) = Q^*(b)$.

**(3) Alignment of online realized-spend subgradient and zero KKT gap.** For any scalar $\lambda \ge 0$ and any measurable selection $m_{\text{uncal}}(x; \lambda) \in \arg\max_m (q_m(x) - \lambda \hat{c}_m(x))$, Danskin's theorem implies that $-\big(\mathbb{E}_x[\hat{c}_{m_{\text{uncal}}(x; \lambda)}(x)] - b/\kappa\big) \in \partial_\lambda \tilde{g}(\lambda; b)$. Multiplying by $\kappa > 0$, the expected online billing feedback signal used by uncalibrated scalar pacers (`pd_base`, `ema`, `pathwise`) is

$$\mathbb{E}_x\big[c_{m_{\text{uncal}}(x; \lambda)}(x) - b\big] = \kappa\,\mathbb{E}_x\big[\hat{c}_{m_{\text{uncal}}(x; \lambda)}(x)\big] - b = \kappa\left(\mathbb{E}_x\big[\hat{c}_{m_{\text{uncal}}(x; \lambda)}(x)\big] - \frac{b}{\kappa}\right) \in -\kappa\,\partial_\lambda \tilde{g}(\lambda; b).$$

Thus, the realized-cost residual $c_t - b$ is an exact positive scalar multiple ($\kappa > 0$) of the negative stochastic subgradient of the convex dual $\tilde{g}(\lambda; b)$. Consequently, the scalar dual update converges to the exact rescaled shadow price $\tilde{\lambda} = \kappa \lambda^*$ (subject to the standard $O(1/\sqrt{T})$ stochastic subgradient rate for diminishing steps or $O(\eta)$ steady-state noise), where the induced policy satisfies all three KKT conditions of $Q^*(b)$ and attains $\Delta Q_{\text{KKT}}^{\text{unif}} = 0$. $\square$

**Empirical Corollary (RouterBench 0-shot $\to$ 5-shot).** When few-shot prompting inflates prompt lengths uniformly across tasks and models by $\kappa \in [4.87\times, 4.94\times]$ (`26,802` deduplicated aligned pairs, `1.43%` dispersion; `4.90x–4.97x` on test split), an uncalibrated scalar pacer simply inflates $\lambda_t \to \kappa \lambda^*$ and achieves the same Pareto frontier as an oracle-calibrated router (`PD-Base 0.8302` vs `TrueC-PD 0.8303`, while `Static-Lambda` collapses by `34.1%`–`40.6%`). Hence uniform cost shift does **not** motivate per-query or per-model billing calibration; *heterogeneous* cost shift does.

---

## 3. Theorem 1: Heterogeneous Cost-Shift KKT Impossibility & Lemma 1

We now prove the central theoretical obstruction of the thesis: when $\rho_m(x)$ varies heterogeneously across queries or models across active decision boundaries, **no scalar shadow price $\lambda \ge 0$ can replicate the KKT-optimal policy**.

### 3.1 Exact KKT Regret Decomposition & Supporting-Hyperplane Geometry

First, we establish an exact identity expressing the suboptimality of *any* budget-feasible policy in terms of its pointwise vertical gap from the KKT supporting hyperplane.

**Lemma 1 (Exact Lagrangian KKT Regret Identity).**  
*Let $(Q^*(b), \lambda^*)$ be primal-dual optimal for the true-cost problem $Q^*(b)$. For any query $x \in \mathcal{X}$ and model $m \in \mathcal{M}$, define the nonnegative **pointwise KKT supporting-hyperplane gap***

$$\Delta_{\text{Lag}}(x, m; \lambda^*) := \max_{k \in \mathcal{M}}\big(q_k(x) - \lambda^* c_k(x)\big) - \big(q_m(x) - \lambda^* c_m(x)\big) \ge 0.$$

*Then for EVERY feasible randomized policy $\pi : \mathcal{X} \to \Delta_M$ satisfying $\mathbb{E}_x[\langle \pi(x), c(x) \rangle] \le b$:*

$$Q^*(b) - \mathbb{E}_x\big[\langle \pi(x), q(x) \rangle\big] = \underbrace{\lambda^*\Big(b - \mathbb{E}_x\big[\langle \pi(x), c(x) \rangle\big]\Big)}_{\ge\, 0\;\text{(unused budget slack)}} + \underbrace{\mathbb{E}_x\!\left[\sum_{m=1}^M \pi_m(x)\,\Delta_{\text{Lag}}(x, m; \lambda^*)\right]}_{\ge\, 0\;\text{(expected supporting-hyperplane gap)}}.$$

*Proof.* Using strong duality $Q^*(b) = \lambda^* b + \mathbb{E}_x[\max_k (q_k(x) - \lambda^* c_k(x))]$, subtract $\mathbb{E}_x[\langle \pi(x), q(x) \rangle]$ and add and subtract $\lambda^* \mathbb{E}_x[\langle \pi(x), c(x) \rangle]$:

$$\begin{aligned}
Q^*(b) - \mathbb{E}_x\big[\langle \pi(x), q(x) \rangle\big]
&= \lambda^*\Big(b - \mathbb{E}_x\big[\langle \pi(x), c(x) \rangle\big]\Big) + \mathbb{E}_x\!\left[\max_{k \in \mathcal{M}}\big(q_k(x) - \lambda^* c_k(x)\big) - \sum_{m=1}^M \pi_m(x)\big(q_m(x) - \lambda^* c_m(x)\big)\right] \\
&= \lambda^*\Big(b - \mathbb{E}_x\big[\langle \pi(x), c(x) \rangle\big]\Big) + \mathbb{E}_x\!\left[\sum_{m=1}^M \pi_m(x)\,\Delta_{\text{Lag}}(x, m; \lambda^*)\right],
\end{aligned}$$

where the last equality uses $\sum_{m=1}^M \pi_m(x) = 1$. Both terms are nonnegative because $\lambda^* \ge 0$, $\mathbb{E}_x[\langle \pi(x), c(x) \rangle] \le b$, $\pi_m(x) \ge 0$, and $\Delta_{\text{Lag}}(x, m; \lambda^*) \ge 0$. $\square$

**Geometric Interpretation.** In the true cost-quality plane $\mathbb{R}^2$ for query $x$, the line $L^*(x) := \{(c, q) : q - \lambda^* c = \max_k (q_k(x) - \lambda^* c_k(x))\}$ is the **supporting hyperplane of slope $\lambda^*$** to the upper concave envelope of $\{(c_k(x), q_k(x))\}_{k=1}^M$. The quantity $\Delta_{\text{Lag}}(x, m; \lambda^*)$ is the exact vertical distance by which model $m$ lies below $L^*(x)$.

Comparing the true KKT score against an uncalibrated scalar-pacer score with $\hat{q}_m(x) = q_m(x)$:

- **KKT-optimal score:** $q_m(x) - \lambda^* c_m(x) = q_m(x) - \big(\lambda^* \rho_m(x)\big)\,\hat{c}_m(x)$ (a **query-and-model-dependent effective multiplier field** $\Lambda^*(x, m) = \lambda^* \rho_m(x)$).
- **Uncalibrated scalar-pacer score:** $q_m(x) - \lambda \hat{c}_m(x) = q_m(x) - \big(\lambda / \rho_m(x)\big)\, c_m(x)$ (a **warped supporting slope** $\lambda / \rho_m(x)$ in true-cost coordinates).

For any pair of models $(i, j)$ with $\hat{c}_j(x) > \hat{c}_i(x)$ and $c_j(x) > c_i(x)$, define the **true** and **perceived** marginal quality-per-dollar chords and the **incremental shift factor**:

$$r_{i \to j}^{\text{true}}(x) := \frac{q_j(x) - q_i(x)}{c_j(x) - c_i(x)}, \qquad r_{i \to j}^{\text{hat}}(x) := \frac{q_j(x) - q_i(x)}{\hat{c}_j(x) - \hat{c}_i(x)} = \bar{\rho}_{ij}(x)\, r_{i \to j}^{\text{true}}(x), \qquad \bar{\rho}_{ij}(x) := \frac{\rho_j(x)\hat{c}_j(x) - \rho_i(x)\hat{c}_i(x)}{\hat{c}_j(x) - \hat{c}_i(x)}.$$

Notice two canonical mechanisms generating heterogeneity in $\bar{\rho}_{ij}(x)$:
- **Query-heterogeneous shift** ($\rho_m(x) = \rho(x)$): $\bar{\rho}_{ij}(x) = \rho(x)$ differs across ID vs. OOD queries ($\rho(x_{\text{OOD}}) \neq \rho(x_{\text{ID}})$).
- **Model-heterogeneous shift** ($\rho_m(x) = \rho_m$): $\bar{\rho}_{ij}(x)$ differs across model transitions $(i \to j)$ (e.g., an unannounced API price hike $\rho_j > \rho_i = 1$ yields $\bar{\rho}_{ij}(x) = \rho_j + (\rho_j - 1)\frac{\hat{c}_i(x)}{\hat{c}_j(x) - \hat{c}_i(x)} > \rho_j > 1$, strictly amplifying the distortion along the $(i \to j)$ boundary relative to unshocked tiers).

### 3.2 Proof of KKT Impossibility

**Theorem 1 (Heterogeneous Cost-Shift KKT Impossibility and Mixing Scope).**  
*Assume $\hat{q}_m(x) = q_m(x)$ and a binding budget $b \in (c_{\min}, c_{\max}^{\text{opt}})$ with optimal KKT shadow price $\lambda^* > 0$. Suppose the billing-ratio field $\rho_m(x)$ exhibits **active-boundary heterogeneity**: there exist measurable positive-probability events $\mathcal{S}_{\text{low}}, \mathcal{S}_{\text{high}} \subseteq \mathcal{X}$ ($\mathcal{P}(\mathcal{S}_{\text{low}}) > 0$, $\mathcal{P}(\mathcal{S}_{\text{high}}) > 0$), a margin $\varepsilon > 0$, and thresholds $0 < \tau_{\text{low}} < \tau_{\text{high}}$ such that:*

1. *(Under-shifted upgrade region $\mathcal{S}_{\text{low}}$)* *For every $x \in \mathcal{S}_{\text{low}}$, there exist models $(i, j)$ with $\hat{c}_j(x) > \hat{c}_i(x)$ such that $j$ is uniquely KKT-optimal with $\Delta_{\text{Lag}}(x, m; \lambda^*) \ge \varepsilon$ for all $m \neq j$, yet $r_{i \to j}^{\text{hat}}(x) \le \tau_{\text{low}}$.*
2. *(Over-shifted downgrade region $\mathcal{S}_{\text{high}}$)* *For every $x \in \mathcal{S}_{\text{high}}$, there exist models $(i', j')$ with $\hat{c}_{j'}(x) > \hat{c}_{i'}(x)$ such that $i'$ is uniquely KKT-optimal with $\Delta_{\text{Lag}}(x, m; \lambda^*) \ge \varepsilon$ for all $m \neq i'$, yet $r_{i' \to j'}^{\text{hat}}(x) \ge \tau_{\text{high}}$.*

*Let $m_{\text{uncal}}(x; \lambda) \in \arg\max_{m \in \mathcal{M}} \{q_m(x) - \lambda \hat{c}_m(x)\}$ denote any tie-breaking selection of an uncalibrated scalar router. Then:*

1. *(Static Scalar Impossibility)* *For **every** budget-feasible scalar shadow price $\lambda \ge 0$ (satisfying $\mathbb{E}_x[c_{m_{\text{uncal}}(x; \lambda)}(x)] \le b$),*
   $$\Delta Q_{\text{KKT}}(\lambda) := Q^*(b) - \mathbb{E}_x\big[q_{m_{\text{uncal}}(x; \lambda)}(x)\big] \;\ge\; \varepsilon\,\min\!\big\{\mathcal{P}(\mathcal{S}_{\text{low}}),\, \mathcal{P}(\mathcal{S}_{\text{high}})\big\} \;>\; 0.$$
2. *(Adaptive Scalar Trajectory Impossibility on i.i.d. Mixed Streams)* *For **every** budget-feasible randomized or $\mathcal{F}_{t-1}$-measurable adaptive scalar-pacer trajectory $\{\lambda_t\}_{t=1}^T$ selecting $m_{\text{uncal}}(x_t; \lambda_t)$ on an i.i.d. stream $x_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{P}$ (where $\lambda_t \perp x_t$), with empirical multiplier distribution $\nu$ satisfying $\mathbb{E}_{\lambda \sim \nu, x \sim \mathcal{P}}[c_{m_{\text{uncal}}(x; \lambda)}(x)] \le b$,*
   $$\Delta Q_{\text{KKT}}(\nu) := Q^*(b) - \mathbb{E}_{\lambda \sim \nu, x \sim \mathcal{P}}\big[q_{m_{\text{uncal}}(x; \lambda)}(x)\big] \;\ge\; \varepsilon\,\min\!\big\{\mathcal{P}(\mathcal{S}_{\text{low}}),\, \mathcal{P}(\mathcal{S}_{\text{high}})\big\} \;>\; 0.$$
3. *(Temporal Autocorrelation Scope Boundary)* *Part (2) requires $\lambda_t \perp x_t$, which holds when regime run-length $L$ is small compared to dual relaxation $\tau_{\text{dual}} = 1/\eta$ ($L \ll 1/\eta$). On RouterBench `MBPP` ($\eta = 0.02, \tau_{\text{dual}} = 50$), increasing $L \in \{1, 10, 50, 150, 600\}$ produces a monotonic crossover right at $L = 1/\eta = 50$ (`+1.56 pp` at $L=1$, `+0.25 pp` at $L=10$, `-0.31 pp` at $L=50$, `-0.78 pp` at $L=600$, as $|\bar{\lambda}_{\text{OO}} - \bar{\lambda}_{\text{ID}}|$ rises from `3.3` to `298.3`). By contrast, within-block **model-heterogeneous** shifts (single-model API price shocks or CJK per-model tokenizer divergence) preserve scalar impossibility even at $L = \infty$.*

*Proof.*  
Fix any scalar $\lambda \ge 0$. Because $\tau_{\text{low}} < \tau_{\text{high}}$, the real line $[0, \infty)$ is partitioned into two exhaustive cases:

- **Case 1: $\lambda > \tau_{\text{low}}$.**  
  For every $x \in \mathcal{S}_{\text{low}}$, since $r_{i \to j}^{\text{hat}}(x) \le \tau_{\text{low}} < \lambda$ and $\hat{c}_j(x) - \hat{c}_i(x) > 0$,
  $$\big(q_i(x) - \lambda \hat{c}_i(x)\big) - \big(q_j(x) - \lambda \hat{c}_j(x)\big) = \big(\hat{c}_j(x) - \hat{c}_i(x)\big)\,\big(\lambda - r_{i \to j}^{\text{hat}}(x)\big) > 0.$$
  Hence model $j$ is strictly dominated by model $i$ in the uncalibrated Lagrangian score, so $j \notin \arg\max_m \{q_m(x) - \lambda \hat{c}_m(x)\}$. Regardless of tie-breaking, $m_{\text{uncal}}(x; \lambda) \neq j$, which implies $\Delta_{\text{Lag}}(x, m_{\text{uncal}}(x; \lambda); \lambda^*) \ge \varepsilon$ for every $x \in \mathcal{S}_{\text{low}}$. Taking expectations over $x \sim \mathcal{P}$:
  $$\mathbb{E}_x\Big[\Delta_{\text{Lag}}\big(x, m_{\text{uncal}}(x; \lambda); \lambda^*\big)\Big] \ge \varepsilon\,\mathcal{P}(\mathcal{S}_{\text{low}}).$$

- **Case 2: $\lambda \le \tau_{\text{low}}$.**  
  Then $\lambda \le \tau_{\text{low}} < \tau_{\text{high}}$. For every $x \in \mathcal{S}_{\text{high}}$, since $r_{i' \to j'}^{\text{hat}}(x) \ge \tau_{\text{high}} > \lambda$ and $\hat{c}_{j'}(x) - \hat{c}_{i'}(x) > 0$,
  $$\big(q_{j'}(x) - \lambda \hat{c}_{j'}(x)\big) - \big(q_{i'}(x) - \lambda \hat{c}_{i'}(x)\big) = \big(\hat{c}_{j'}(x) - \hat{c}_{i'}(x)\big)\,\big(r_{i' \to j'}^{\text{hat}}(x) - \lambda\big) > 0.$$
  Hence model $i'$ is strictly dominated by model $j'$ in the uncalibrated score, so $m_{\text{uncal}}(x; \lambda) \neq i'$, implying $\Delta_{\text{Lag}}(x, m_{\text{uncal}}(x; \lambda); \lambda^*) \ge \varepsilon$ for every $x \in \mathcal{S}_{\text{high}}$. Therefore:
  $$\mathbb{E}_x\Big[\Delta_{\text{Lag}}\big(x, m_{\text{uncal}}(x; \lambda); \lambda^*\big)\Big] \ge \varepsilon\,\mathcal{P}(\mathcal{S}_{\text{high}}).$$

Combining both cases, **uniformly for every $\lambda \in [0, \infty)$**:

$$\mathbb{E}_x\Big[\Delta_{\text{Lag}}\big(x, m_{\text{uncal}}(x; \lambda); \lambda^*\big)\Big] \;\ge\; \varepsilon\,\min\!\big\{\mathcal{P}(\mathcal{S}_{\text{low}}),\, \mathcal{P}(\mathcal{S}_{\text{high}})\big\} \;>\; 0.$$

Applying Lemma 1 to the deterministic policy $\pi_\lambda(x) = e_{m_{\text{uncal}}(x; \lambda)}$ immediately proves Part (1).

For Part (2), on an i.i.d. stream each $\lambda_t$ is $\mathcal{F}_{t-1}$-measurable and therefore independent of $x_t$. The time-averaged policy $\bar{\pi}(x) := \frac{1}{T}\sum_{t=1}^T \mathbb{E}[e_{m_{\text{uncal}}(x; \lambda_t)}] = \int_0^\infty e_{m_{\text{uncal}}(x; \lambda)}\,d\nu(\lambda)$ is a feasible randomized policy. Substituting $\bar{\pi}$ into Lemma 1 and applying Fubini's theorem (integrand nonnegative):

$$\Delta Q_{\text{KKT}}(\nu) \ge \int_0^\infty \mathbb{E}_x\Big[\Delta_{\text{Lag}}\big(x, m_{\text{uncal}}(x; \lambda); \lambda^*\big)\Big]\,d\nu(\lambda) \ge \int_0^\infty \varepsilon\,\min\!\big\{\mathcal{P}(\mathcal{S}_{\text{low}}),\, \mathcal{P}(\mathcal{S}_{\text{high}})\big\}\,d\nu(\lambda) = \varepsilon\,\min\!\big\{\mathcal{P}(\mathcal{S}_{\text{low}}),\, \mathcal{P}(\mathcal{S}_{\text{high}})\big\} > 0. \qquad \square$$

**Remark (Why Active-Boundary Crossing Arises Automatically Under Heterogeneous $\rho$).**  
Suppose two regimes have distinct shift factors $\bar{\rho}_1 < \bar{\rho}_2$ and $\lambda^* > 0$. Fix any $\bar{\rho}_1 \lambda^* < \tau_{\text{low}} < \tau_{\text{high}} < \bar{\rho}_2 \lambda^*$ and $\delta > 0$. Queries in regime 1 whose true efficiency lies in $(\lambda^* + \delta, \tau_{\text{low}} / \bar{\rho}_1]$ satisfy both $r^{\text{hat}}(x) = \bar{\rho}_1 r^{\text{true}}(x) \le \tau_{\text{low}}$ and $\Delta_{\text{Lag}} \ge \delta \Delta c$ (forming $\mathcal{S}_{\text{low}}$), while queries in regime 2 with true efficiency in $[\tau_{\text{high}} / \bar{\rho}_2, \lambda^* - \delta)$ satisfy $r^{\text{hat}}(x) \ge \tau_{\text{high}}$ (forming $\mathcal{S}_{\text{high}}$), triggering Theorem 1.

---

## 4. Proposition 2: Symmetric Cross-Slice Misallocation Externality

Theorem 1 proves that aggregate quality suffers an irreducible KKT loss. Comparing the uncalibrated mixed-stream equilibrium $\lambda_{\text{mix}}$ directly against the mixed-stream KKT optimum $\lambda^*$ (eliminating $\delta_{\min}$ and pure-ID reference confounding on domains whose baseline OOD prompts naturally cost more than $b$, such as `RAGBench`) captures **both** ID starvation ($\rho_{\text{OOD}} > \rho_{\text{ID}}$) and symmetric OOD starvation ($\rho_{\text{OOD}} < \rho_{\text{ID}}$) in one tight proof.

**Proposition 2 (Symmetric Cross-Slice Misallocation Externality).**  
*Consider a two-slice mixed stream $\mathcal{P}_{\text{mix}} = (1 - \pi)\mathcal{P}_{\text{ID}} + \pi\mathcal{P}_{\text{OOD}}$ ($\pi \in (0, 1)$) under shared budget $b$, with accurate qualities ($\hat{q}_m = q_m$) and distinct slice-level billing multipliers $\rho_{\text{ID}} > 0$ and $\rho_{\text{OOD}} > 0$ ($\rho_{\text{OOD}} \neq \rho_{\text{ID}}$). For slice $s \in \{\text{ID}, \text{OOD}\}$ and true-cost slope $\alpha \ge 0$, define $C_s(\alpha) := \mathbb{E}_s[c_{m^*(x;\alpha)}(x)]$ and $Q_s(\alpha) := \mathbb{E}_s[q_{m^*(x;\alpha)}(x)]$. Suppose both calibrated $\lambda^* > 0$ and uncalibrated $\lambda_{\text{mix}} > 0$ clear budget tightly ($(1-\pi)C_{\text{ID}}(\lambda^*) + \pi C_{\text{OOD}}(\lambda^*) = b = (1-\pi)C_{\text{ID}}(\alpha_{\text{ID}}) + \pi C_{\text{OOD}}(\alpha_{\text{OOD}})$ where $\alpha_s := \lambda_{\text{mix}}/\rho_s$), with $C_s$ strictly decreasing around $\lambda^*$. Then $\lambda^*$ lies strictly between $\alpha_{\text{ID}}$ and $\alpha_{\text{OOD}}$:*
1. *(Relative OOD Underestimation, $\rho_{\text{OOD}} > \rho_{\text{ID}}$ $\implies$ ID Starvation; e.g., `MBPP`, `GSM8K`, `MuSR`)* *We have $\alpha_{\text{OOD}} < \lambda^* < \alpha_{\text{ID}}$, so uncalibrated pacing starves ID ($C_{\text{ID}}(\alpha_{\text{ID}}) < C_{\text{ID}}(\lambda^*)$) with exact $\delta_{\min}$-free loss*
   $$Q_{\text{ID}}(\lambda^*) - Q_{\text{ID}}(\alpha_{\text{ID}}) \;\ge\; \lambda^*\big(C_{\text{ID}}(\lambda^*) - C_{\text{ID}}(\alpha_{\text{ID}})\big) \;=\; \lambda^*\frac{\pi}{1-\pi}\big(C_{\text{OOD}}(\alpha_{\text{OOD}}) - C_{\text{OOD}}(\lambda^*)\big) \;>\; 0.$$
2. *(Relative OOD Overestimation, $\rho_{\text{OOD}} < \rho_{\text{ID}}$ $\implies$ OOD Starvation; e.g., `Chinese-Eval`, `RAGBench`, `MMLU-Pro`, `MATH`)* *By symmetry, $\alpha_{\text{ID}} < \lambda^* < \alpha_{\text{OOD}}$, starving OOD with loss*
   $$Q_{\text{OOD}}(\lambda^*) - Q_{\text{OOD}}(\alpha_{\text{OOD}}) \;\ge\; \lambda^*\big(C_{\text{OOD}}(\lambda^*) - C_{\text{OOD}}(\alpha_{\text{OOD}})\big) \;=\; \lambda^*\frac{1-\pi}{\pi}\big(C_{\text{ID}}(\alpha_{\text{ID}}) - C_{\text{ID}}(\lambda^*)\big) \;>\; 0.$$

*Proof.* Revealed preference yields monotone non-increasing $C_s(\alpha)$ and $Q_s(\alpha_1) - Q_s(\alpha_2) \ge \alpha_1(C_s(\alpha_1) - C_s(\alpha_2))$ for $\alpha_2 > \alpha_1$. Because $\alpha_{\text{ID}} / \alpha_{\text{OOD}} = \rho_{\text{OOD}} / \rho_{\text{ID}} \neq 1$, budget clearing forces $\lambda^*$ strictly between $\alpha_{\text{ID}}$ and $\alpha_{\text{OOD}}$. Evaluating on the higher-priced slice and substituting $(1-\pi)(C_{\text{ID}}(\lambda^*) - C_{\text{ID}}(\alpha_{\text{ID}})) = \pi(C_{\text{OOD}}(\alpha_{\text{OOD}}) - C_{\text{OOD}}(\lambda^*))$ yields (1) and (2). $\square$

*(Scope Note: On single-model mid-tier API price shocks where a shocked cheap arm overtakes a pricier arm, cost-order monotonicity breaks down and $\bar{c}_{\text{mix}}(\lambda)$ can lose monotonicity, amplifying uncalibrated regret.)*

---

## 5. Proposition 3: Concave-Frontier Oscillation Loss

Dual pacers suffer a second, dynamic pathology whenever realized spend $c_t$ oscillates wildly across rounds—caused either by an overly aggressive dual step size $\eta$ or by uncalibrated heavy-tailed spend shocks $c_t \gg b$. On a stationary i.i.d. stream ($x_t \perp \lambda_t$), Jensen's inequality yields:

**Proposition 3 (Concavity of $Q^*(b)$ and Oscillation Loss).**  
*The population LP frontier $Q^*(b)$ is concave and non-decreasing on $[c_{\min}, \infty)$. Under stationary i.i.d. arrivals ($x_t \perp \lambda_t$), any online dual policy with random $\lambda_t$, $B_t := \mathbb{E}[c_{m(\lambda_t)}(x) \mid \lambda_t]$, and $\bar{b} := \mathbb{E}[B_t] \le b$ obeys*
$$\mathbb{E}\big[Q(\lambda_t)\big] \;\le\; \mathbb{E}\big[Q^*(B_t)\big] \;\le\; Q^*\big(\mathbb{E}[B_t]\big) \;=\; Q^*(\bar{b}) \;\le\; Q^*(b),$$
*with $Q^*(\bar{b}) - \mathbb{E}[Q(\lambda_t)] \ge \frac{\mu_Q}{2}\mathrm{Var}(B_t)$ under $\mu_Q$-strong concavity.* *(Empirical Note: `hijacking_theory.py` tests Obs 1/Thm 1/Prop 2/Prop 4/Cor 4.1; Proposition 3 is verified empirically in Suite B2 across $\eta \in \{0.005, 0.02, 0.08, 0.25\}$, where `MBPP` reverses sign at $\eta \ge 0.08$, establishing $\eta \le 0.02$.)*

To adapt online to non-stationary cost shifts and API price shocks without diverging on sparse or unexcited prompt features, BiCaR replaces standard forgetting-factor Recursive Least Squares (RLS) with a **Discounted Bounded-Gram exponentially-weighted ridge estimator**. We now state uniform spectral conditioning and weight-norm bounds, and contrast them analytically with the exponential blow-up of unregularized RLS.

### 6.1 Discounted-Gram Formulation & Exact Uniform Bounds *(Prior-Art Credited)*

**Proposition 4 (Discounted-Gram Spectral Stability & Clipped-Residual Envelope vs. RLS Wind-Up).** *(Explicitly credits discounted-ridge & adaptive-control prior art: Russac, Vernade, & Cappé, NeurIPS 2019; Salgado, Goodwin, & Middleton, 1988; Horita et al., 2004; Lai & Bernstein, IEEE TAC 2024.)*  
*Fix dimension $p \ge 1$, forgetting factor $\gamma \in (0, 1)$, ridge anchor $\mu > 0$ (`reg`), residual bound $B_y > 0$, and context radius $R > 0$. Initialize $A_0 = 0_{p \times p}$ and $b_0 = 0_p$. For each $t = 1, 2, \dots$, given any sequence of context vectors $\psi_t \in \mathbb{R}^p$ with $\|\psi_t\|_2 \le R$ and scalar targets $y_t \in \mathbb{R}$ with $|y_t| \le B_y$ (which holds unconditionally in standalone `shared`, standalone `per_model`, and coupled `BiCaR-Hier-Clip` via 1-line cross-residual clipping—a zero-cost mathematical soundness closure with `< 0.01 pp` empirical gap across 3,255 paired runs), define:*

$$A_t = \gamma A_{t-1} + \psi_t \psi_t^\top, \qquad b_t = \gamma b_{t-1} + y_t \psi_t, \qquad w_t = (A_t + \mu I_p)^{-1} b_t.$$

*Then for **all** $t \ge 1$ (uniformly over arbitrary, possibly rank-deficient or adversarial input sequences):*

1. *(Uniform Positive Definiteness & Spectral Lower Bound)*
   $$\lambda_{\min}(A_t + \mu I_p) \;\ge\; \mu \;>\; 0, \qquad \big\|(A_t + \mu I_p)^{-1}\big\|_2 \;\le\; \frac{1}{\mu}.$$
2. *(Uniform Condition-Number Bound)*
   $$\lambda_{\max}(A_t + \mu I_p) \;<\; \mu + \frac{R^2}{1 - \gamma}, \qquad \kappa_2(A_t + \mu I_p) := \frac{\lambda_{\max}(A_t + \mu I_p)}{\lambda_{\min}(A_t + \mu I_p)} \;<\; 1 + \frac{R^2}{\mu(1 - \gamma)}.$$
3. *(Uniform Sufficient-Statistic RHS Norm Bound)*
   $$\|b_t\|_2 \;\le\; B_y R \sum_{k=0}^{t-1} \gamma^k \;=\; B_y R\,\frac{1 - \gamma^t}{1 - \gamma} \;<\; \frac{B_y R}{1 - \gamma}.$$
4. *(Uniform Weight-Norm Bound)*
   $$\|w_t\|_2 \;\le\; \big\|(A_t + \mu I_p)^{-1}\big\|_2\,\|b_t\|_2 \;\le\; \frac{B_y R}{\mu}\,\frac{1 - \gamma^t}{1 - \gamma} \;<\; \frac{B_y R}{\mu(1 - \gamma)}.$$

*Proof.*  
First, unroll the linear recurrences from $A_0 = 0_{p \times p}$, $b_0 = 0_p$ by induction on $t \ge 1$:

$$A_t = \sum_{s=1}^t \gamma^{t-s}\,\psi_s \psi_s^\top, \qquad b_t = \sum_{s=1}^t \gamma^{t-s}\,y_s \psi_s.$$

**(1) Spectral lower bound.** Clearly $A_t = A_t^\top$ is symmetric. For any vector $v \in \mathbb{R}^p$,

$$v^\top A_t v = \sum_{s=1}^t \gamma^{t-s}\big(\psi_s^\top v\big)^2 \ge 0,$$

because $\gamma^{t-s} > 0$ and $(\psi_s^\top v)^2 \ge 0$ for every $s \in \{1, \dots, t\}$. Hence $A_t \succeq 0$. Consequently, for every unit vector $v \in \mathbb{R}^p$ ($\|v\|_2 = 1$),

$$v^\top (A_t + \mu I_p) v = v^\top A_t v + \mu \|v\|_2^2 \ge \mu > 0.$$

By the Rayleigh-Ritz variational characterization of the minimum eigenvalue of a real symmetric matrix,

$$\lambda_{\min}(A_t + \mu I_p) = \min_{\|v\|_2 = 1} v^\top (A_t + \mu I_p) v \ge \mu > 0.$$

In particular, $A_t + \mu I_p$ is strictly positive definite (hence invertible) for every $t \ge 1$, and its inverse is symmetric positive definite with Euclidean operator norm

$$\big\|(A_t + \mu I_p)^{-1}\big\|_2 = \lambda_{\max}\!\big((A_t + \mu I_p)^{-1}\big) = \frac{1}{\lambda_{\min}(A_t + \mu I_p)} \le \frac{1}{\mu}.$$

**(2) Spectral upper bound and condition number.** Since each rank-1 term has spectral norm $\|\psi_s \psi_s^\top\|_2 = \|\psi_s\|_2^2 \le R^2$, the triangle inequality yields

$$\lambda_{\max}(A_t + \mu I_p) = \mu + \|A_t\|_2 \le \mu + \sum_{s=1}^t \gamma^{t-s} \|\psi_s\|_2^2 \le \mu + R^2 \sum_{k=0}^{t-1} \gamma^k = \mu + R^2 \frac{1 - \gamma^t}{1 - \gamma} < \mu + \frac{R^2}{1 - \gamma}.$$

Dividing by $\lambda_{\min}(A_t + \mu I_p) \ge \mu$ yields $\kappa_2(A_t + \mu I_p) < 1 + \frac{R^2}{\mu(1-\gamma)}$.

**(3) RHS norm bound.** By the triangle inequality, $|y_s| \le B_y$, and $\|\psi_s\|_2 \le R$:

$$\|b_t\|_2 = \left\|\sum_{s=1}^t \gamma^{t-s} y_s \psi_s\right\|_2 \le \sum_{s=1}^t \gamma^{t-s} |y_s|\,\|\psi_s\|_2 \le B_y R \sum_{k=0}^{t-1} \gamma^k = B_y R\,\frac{1 - \gamma^t}{1 - \gamma} < \frac{B_y R}{1 - \gamma}.$$

**(4) Uniform weight-norm bound.** By submultiplicativity of the Euclidean operator norm and Parts (1) and (3):

$$\|w_t\|_2 = \big\|(A_t + \mu I_p)^{-1} b_t\big\|_2 \le \big\|(A_t + \mu I_p)^{-1}\big\|_2\,\|b_t\|_2 \le \frac{1}{\mu}\cdot B_y R\,\frac{1 - \gamma^t}{1 - \gamma} < \frac{B_y R}{\mu(1 - \gamma)}. \qquad \square$$

**Variational Interpretation (Why Bounded-Gram Never Loses Its Prior).**  
Setting $\nabla_w J_t(w) = 0$ shows that $w_t = (A_t + \mu I_p)^{-1} b_t$ is the unique global minimizer of

$$J_t(w) = \sum_{s=1}^t \gamma^{t-s}\big(y_s - \psi_s^\top w\big)^2 + \mu \|w\|_2^2.$$

Crucially, the data-fidelity term decays exponentially at rate $\gamma^{t-s}$ to adapt to non-stationary shocks, whereas the Empirical-Bayes Tikhonov anchor $\mu \|w\|_2^2$ remains **undecayed** at full strength $\mu$ for all $t \ge 1$.

### 6.2 Analytical Contrast: Exponential Covariance Divergence of Unregularized Forgetting-Factor RLS

Consider standard forgetting-factor RLS initialized with symmetric positive definite covariance $P_0 \succ 0$ (e.g., $P_0 = \alpha_0 I_p$, with $\alpha_0 = 0.25$ in `src/theory/hijacking_theory.py` and `src/routing/bicar.py`):

$$g_t = \frac{P_{t-1}\psi_t}{\gamma + \psi_t^\top P_{t-1}\psi_t}, \qquad P_t = \frac{1}{\gamma}\!\left(P_{t-1} - \frac{P_{t-1}\psi_t \psi_t^\top P_{t-1}}{\gamma + \psi_t^\top P_{t-1}\psi_t}\right), \qquad t \ge 1.$$

**Corollary 4.1 (Exponential Covariance Wind-Up of Unregularized Forgetting-Factor RLS).**  
*For every $t \ge 1$, $P_t$ satisfies the exact precision identity $P_t^{-1} = \gamma^t P_0^{-1} + A_t$. Let $v \in \mathbb{R}^p \setminus \{0\}$ be any direction orthogonal to the observed subspace, i.e., $v \perp \mathrm{span}\{\psi_1, \dots, \psi_t\}$. Then:*

1. *(Exact Exponential Blow-Up Under Isotropic Initialization $P_0 = \alpha_0 I_p$)*
   $$P_t v = \gamma^{-t} P_0 v \quad \Longrightarrow \quad v^\top P_t v = \gamma^{-t}\, v^\top P_0 v = \alpha_0 \|v\|_2^2\, \gamma^{-t} \;\xrightarrow{t \to \infty}\; +\infty.$$
2. *(General SPD Initialization Lower Bound)* *For arbitrary $P_0 \succ 0$,*
   $$v^\top P_t v \;\ge\; \frac{\|v\|_2^4}{v^\top P_0^{-1} v}\,\gamma^{-t} \;\ge\; \lambda_{\min}(P_0)\,\|v\|_2^2\,\gamma^{-t} \;\xrightarrow{t \to \infty}\; +\infty.$$

*Proof.*  
We verify $P_t^{-1} = \gamma^t P_0^{-1} + A_t$ by induction on $t$. At $t = 0$, $A_0 = 0$ gives $P_0^{-1} = \gamma^0 P_0^{-1} + A_0$. Assuming $P_{t-1}^{-1} = \gamma^{t-1} P_0^{-1} + A_{t-1}$, apply the Sherman-Morrison formula to the rank-1 update $(\gamma P_{t-1}^{-1} + \psi_t \psi_t^\top)^{-1}$:

$$\big(\gamma P_{t-1}^{-1} + \psi_t \psi_t^\top\big)^{-1} = \gamma^{-1} P_{t-1} - \frac{(\gamma^{-1} P_{t-1})\psi_t \psi_t^\top (\gamma^{-1} P_{t-1})}{1 + \psi_t^\top (\gamma^{-1} P_{t-1}) \psi_t} = \frac{1}{\gamma}\!\left(P_{t-1} - \frac{P_{t-1}\psi_t \psi_t^\top P_{t-1}}{\gamma + \psi_t^\top P_{t-1}\psi_t}\right) = P_t.$$

Therefore $P_t^{-1} = \gamma P_{t-1}^{-1} + \psi_t \psi_t^\top = \gamma^t P_0^{-1} + \gamma A_{t-1} + \psi_t \psi_t^\top = \gamma^t P_0^{-1} + A_t$.

Now suppose $v \perp \mathrm{span}\{\psi_1, \dots, \psi_t\}$, so $\psi_s^\top v = 0$ for all $1 \le s \le t$, and hence $A_t v = 0$.
- Under $P_0 = \alpha_0 I_p$, $P_t^{-1} v = (\gamma^t \alpha_0^{-1} I_p + A_t) v = \gamma^t \alpha_0^{-1} v$. Multiplying on the left by $P_t$ yields $v = \gamma^t \alpha_0^{-1} P_t v$, i.e., $P_t v = \gamma^{-t} \alpha_0 v = \gamma^{-t} P_0 v$, hence $v^\top P_t v = \gamma^{-t} v^\top P_0 v \to +\infty$ exponentially as $t \to \infty$.
- For general $P_0 \succ 0$, $v^\top P_t^{-1} v = \gamma^t v^\top P_0^{-1} v$. By Cauchy-Schwarz applied to $P_t^{1/2} v$ and $P_t^{-1/2} v$:
  $$\|v\|_2^4 = \big(v^\top v\big)^2 = \big((P_t^{1/2} v)^\top (P_t^{-1/2} v)\big)^2 \le \big(v^\top P_t v\big)\big(v^\top P_t^{-1} v\big) = \big(v^\top P_t v\big)\big(\gamma^t v^\top P_0^{-1} v\big),$$
  which rearranges directly to $v^\top P_t v \ge \frac{\|v\|_2^4}{v^\top P_0^{-1} v} \gamma^{-t} \ge \lambda_{\min}(P_0)\|v\|_2^2 \gamma^{-t} \to +\infty$. $\square$

**Mechanism of Failure in Multi-LLM Routing:** Standard forgetting-factor RLS implicitly minimizes $\sum_{s=1}^t \gamma^{t-s}(y_s - \psi_s^\top w)^2 + \gamma^t w^\top P_0^{-1} w$, exponentially erasing its regularization prior $\gamma^t P_0^{-1} \to 0$ along every unexcited feature direction. In online LLM traffic, features such as `non_ascii_ratio`, `code_markers`, or `math_markers` routinely remain zero for hundreds of consecutive English prose queries. With $\gamma = 0.99$ and $t = 1{,}000$, the covariance along an unexcited feature grows by $\gamma^{-1000} \approx 23{,}164\times$. The moment a single OOD burst arrives exciting that coordinate, the blown-up covariance induces an explosive Kalman gain and severe weight overshoot. Bounded-Gram permanently anchors $A_t + \mu I_p \succeq \mu I_p$, eliminating covariance wind-up by construction.

**Real-Data Long-Horizon RLS Collapse (`rescue/test_rls_failure_regime.py` & `Diag 6` in `rescue/omega_inf_diagnostics/diagnostics_summary.json`, Full-Rank `min_sv = 8.56`, RouterBench `PureASCII -> Chinese-Eval`):** Over short horizons (`T = 1,500–2,500`), forgetting-factor RLS masks instability because $\kappa_2(P_{\text{rls}}) < 1/\epsilon_{\text{float64}}$. Beyond $t \ge 3{,}500$ ($T = 5{,}000\text{–}6{,}000$), $\lambda_{\max}(P_{\text{sh}})$ crosses $4.05 \times 10^{11}$ (`T=5,000`) to $1.25 \times 10^{15}$ (`T=6,000`), Sherman-Morrison subtraction loses floating-point SPD (single-thread `Diag 6`: $\lambda_{\min}(P_{\text{sh}}) = -5.89 \times 10^3$ at `T=5,000` and $-1.08 \times 10^5$ at `T=6,000`; multi-thread BLAS `test_rls_failure_regime.py`: $\lambda_{\min} = -4.58 \times 10^5$ at $t=4{,}500$), weights explode to $10^6\text{–}5.14 \times 10^7$, and `UnbRLS` collapses OOD even with `clip_corr=[-2.2, 2.5]` enabled (`0.3743` vs `0.3853` at single-thread `T=5,000` [`0.3608` under multi-threaded BLAS]; **`0.2976` vs `0.3847`, `-8.71 pp` at single-thread `T=6,000`**, spanning `-2.45` to `-5.84 pp` under multi-threaded BLAS) and crashes by **`-12.13 pp`** single-thread (`-13.78 pp` multi-thread, `0.2634` vs `0.3847`, `1,304` overflows; `228` overflows at `T=5,000` multi-thread) when unclipped. Crucially, **`Joseph-Unreg-RLS(clip)`** postpones SPD breakdown at single-thread `T=5,000` ($\lambda_{\min}=1.64\times 10^{-4}$, yet covariance wind-up persists with $\lambda_{\max}=4.05\times 10^{11}$, $\|w_{\text{sh}}\|_2=17.56$) before losing float64 SPD itself at `T=6,000` ($\lambda_{\min}=-3.54\times 10^2$, $\lambda_{\max}=1.25\times 10^{15}$, $\|w_{\text{sh}}\|_2=7.67\times 10^4$), whereas **`Chol-Reg-RLS`** matches `BiCaR-Hier-Clip` (`0.3866 / 0.3835` OOD Q, $\lambda_{\max}(P_{\text{BG}}) \le 1/\mu_{\text{sh}} = 3.33\times 10^{-2}$ and $\lambda_{\min}(A_t + \mu_{\text{sh}} I) \ge 30.0$, $\|w\|_2 \le 0.47$, `0` overflows) identically.

**Production Parameter Instantiation (`src/features/featurizer.py` lines 69, 89, 110 & `src/routing/bicar.py` lines 225–257).**  
Because `PromptFeaturizer` (`src/features/featurizer.py`, lines 69, 89, 110) clips every standardized dense feature to $[-5.0, 5.0]$, the augmented context vectors satisfy deterministic norm bounds:
- Shared context $\psi(x) = [1, \phi(x)^\top]^\top \in \mathbb{R}^{19}$: $R_{\text{sh}} = \sqrt{1^2 + 18 \cdot 5^2} = \sqrt{451} \approx 21.2368$. With $B_y = 3.0$, $\mu_{\text{sh}} = 30.0$, $\gamma_{\text{sh}} = 0.992$, a standalone shared Bounded-Gram module satisfies $\|w_{\text{sh}, t}\|_2 < \frac{3.0\sqrt{451}}{30.0 \cdot 0.008} = 12.5\sqrt{451} \approx 265.46$ and $\lambda_{\min}(A_{\text{sh}, t} + 30 I_{19}) \ge 30.0$ for all $t \ge 1$.
- Per-model context $\psi_m(x) = [1, \phi_3(x)]^\top \in \mathbb{R}^2$: $R_m = \sqrt{1^2 + 5^2} = \sqrt{26} \approx 5.0990$. With $B_y = 3.0$, $\mu_m = 15.0$, $\gamma_m = 0.985$, a standalone per-model Bounded-Gram module satisfies $\|w_{m, t}\|_2 < \frac{3.0\sqrt{26}}{15.0 \cdot 0.015} = \frac{40}{3}\sqrt{26} \approx 67.99$ and $\lambda_{\min}(A_{m, t} + 15 I_2) \ge 15.0$ for all $t \ge 1$. *(See Section 9.4 for the exact scope note on alternating Gauss-Seidel coupling in `BiCaR-Hier`.)*

### 6.3 First-Principles Root-Cause Analysis: Why `EWMA-PM` Outperforms `BiCaR-Hier` on Tariff Shocks & Ex-Ante Hard-Cap Impossibility

#### A. Closed-Form Alternating Gauss-Seidel Leakage & Asymmetric Timescales
Comparing `EWMA-PM` ($\gamma_{\text{pm}} = 0.95, \mu_{\text{pm}} = 2.0$) against `BiCaR-Hier` / `BiCaR-Hier-Clip` ($\gamma_{\text{sh}} = 0.992, \mu_{\text{sh}} = 30.0$; $\gamma_m = 0.985, \mu_m = 15.0$) under a sudden warm-start single-arm tariff shock $\Delta = \ln 5 = 1.6094$ on arm $1$ (visited with probability $p_1$) reveals three compounding mechanisms:

1. **Warm-Start Adaptation Speed Gap (`3.20x–3.74x`):** After $k$ post-shock visits to the shocked arm, the uncoupled scalar response fraction is $f(k; \gamma, \mu) = \frac{1 - \gamma^k}{1 + (1-\gamma)\mu}$. `EWMA-PM` forgets pre-shock history with half-life $h_{1/2} = \frac{\ln 2}{|\ln 0.95|} = 13.51$ visits vs. `BiCaR-Hier` $h_{1/2} = \frac{\ln 2}{|\ln 0.985|} = 45.86$ visits (`3.40x` slower), compounded by `7.5x` heavier ridge shrinkage ($\mu_m = 15$ vs. $2$). In the coupled system (`rescue_v3/v3_diagnostics_summary.json`), `EWMA-PM` separates the shocked arm **`3.74x` faster at $k=1$** (`0.07316` vs. `0.01958` nats), `3.20x` faster at $k=10$ (`0.5871` vs. `0.1832` nats), and `2.41x` faster at $k=30$ (`1.1491` vs. `0.4766` nats).
2. **Permanent Shared-Intercept Leakage (Exact Fixed Point):** Because both $w_{\text{sh}}$ and $w_m$ include an intercept coordinate ($\phi_0 = 1$, an over-parameterized additive backfitting structure in the sense of Buja, Hastie, & Tibshirani, 1989 and Hybrid LinUCB, Li et al., 2010), Gauss-Seidel updates satisfy the steady-state fixed point with $c_{\text{sh}} = (1 - 0.992)\cdot 30 = 0.24$ and $c_m = (1 - 0.985)\cdot 15 = 0.225$:
   $$w_{\text{sh}}^* = \frac{c_m}{(1 + c_{\text{sh}})(1 + c_m) - 1} p_1 \Delta = \frac{0.225}{1.24 \times 1.225 - 1} p_1 \Delta = \frac{75}{173} p_1 \Delta \approx 0.4335 \, p_1 \Delta.$$
   This permanently leaks positive cost bias onto **all unshocked arms**, shrinking relative arm separation and delaying traffic substitution.
3. **Wall-Clock vs. Event-Time Decay Asymmetry:** $A_{\text{sh}}$ decays on every query (wall-clock time), whereas $A_m$ decays only on visits to arm $m$ (event time), forcing $w_{\text{sh}}$ to absorb shocks first whenever $p_1$ is small.

#### B. Proposition 5 (Ex-Ante Hard-Cap Impossibility Under Unbounded Post-Call Billing Tails)
**Proposition 5 (Ex-Ante Hard-Cap Impossibility).** *Consider any sequential routing policy selecting $m_t \in \mathcal{M}$ measurably w.r.t. $\sigma(\mathcal{F}_{t-1}, x_t)$ where the realized invoice $c_{t, m_t}$ is revealed only ex-post. If the candidate pool contains an arm whose conditional billing support exceeds the remaining reserve margin—specifically $\mathbb{P}(c_{t, m} > B_{\text{rem}} + \epsilon B \mid \mathcal{F}_{t-1}, x_t) > 0$ for some selected non-fallback arm $m$ (e.g., an unpredicted latent Chain-of-Thought reasoning trace costing $\$0.523 = 79.4\%$ of total $B$ on AutoBench-2026-10)—then no ex-ante affordability mask based on $\hat{c}_{t,m}$ can guarantee $\sum_{t=1}^T c_{t, m_t} \le B$ almost surely. Strict hard spending caps require provider-side `max_tokens` limits or prepaid account hard stops; the router's affordability check is therefore strictly a **soft ex-ante reserve guard**.*  
*Proof.* Immediately prior to round $t$, $m_t$ is fixed given $(\mathcal{F}_{t-1}, x_t)$. On the positive-probability event $\{c_{t, m_t} > B - C_{\text{cum}, t-1}\}$, cumulative spend satisfies $C_{\text{cum}, t} = C_{\text{cum}, t-1} + c_{t, m_t} > B$ irrespective of any ex-post fallback applied at rounds $s > t$. $\square$

---

## 7. Algorithm 1 (`BiCaR-Hier` / `BiCaR-Hier-Clip`): Exact Pseudocode & Computational Complexity

`BiCaR-Hier` (`run_bicar_policy` in `src/routing/bicar.py`) decomposes the log-billing residual $\delta_m(x) = \log(c_m(x) / \hat{c}_m(x))$ hierarchically into a **shared prompt-context level** (transferring prompt-driven shifts rapidly across all $M$ models) and a **compact per-model residual level** (capturing model-specific API price shocks and tokenizer inflation such as CJK `non_ascii_ratio`):

$$\hat{\delta}_{t, m} = \mathrm{clip}\!\Big(w_{\text{sh}}^\top \psi(x_t) + w_m^\top \psi_m(x_t),\; c_{\text{lo}},\; c_{\text{hi}}\Big), \qquad \hat{c}_{t, m}^{\text{eff}} = \hat{c}_m(x_t)\,\exp\!\big(\hat{\delta}_{t, m}\big).$$

### 7.1 Exact Pseudocode

```text
Algorithm 1: BiCaR-Hier (Hierarchical Bounded-Gram Online Label-Free Billing Calibration)
──────────────────────────────────────────────────────────────────────────────────────────
Input:
  Horizon T, model count M, target per-query budget b > 0, total budget B = T * b,
  cheapest fallback index m_0 with prior mean cost c_fb, initial dual price lambda_init,
  ex-ante predictors (q_hat, c_hat), standardized [-5, 5]-clipped context phi(x_t) in R^d
  (d = 18: 10 surface cues + top-8 TF-IDF SVD; column index 3 = standardized non_ascii_ratio),
  drop-in pacer in {'pd_base', 'ema', 'pathwise'} with step size eta (and beta_ema for 'ema').

Frozen Hyperparameters (state/experimental_protocol.json):
  p = d + 1 = 19,  p_m = 2,  pm_cols = (3,),
  gamma_sh = 0.992,  mu_sh = 30.0,  K_resolve = 5,
  gamma_m  = 0.985,  mu_m  = 15.0,
  B_y = 3.0,  [c_lo, c_hi] = [-2.2, 2.5],  b_s = max(b, 1e-6),  lambda_max = 100.0 / b_s.

Initialize:
  A_sh <- 0_{p x p},   b_sh <- 0_p,   w_sh <- 0_p
  For m = 1, ..., M:
      A_m <- 0_{p_m x p_m},   b_m <- 0_{p_m},   w_m <- 0_{p_m}
  lambda <- clip(lambda_init, 0, lambda_max),   e_ema <- 0.0,   C_cum <- 0.0

For t = 0, 1, ..., T - 1:
  1.  r_t <- T - t,   B_rem <- B - C_cum
  2.  Construct augmented ex-ante context vectors:
        psi_t   <- [1, phi(x_t)^T]^T          in R^p
        psi_m,t <- [1, phi_3(x_t)]^T          in R^{p_m}

  3.  If enforce_hard_cap and B_rem <= (r_t - 1) * c_fb + 0.5 * c_fb:
        m_t <- m_0                            // Forced hard-cap budget reserve fallback
      Else:
        // (a) Hierarchical calibrated ex-ante cost prediction
        s_sh   <- psi_t^T w_sh
        s_mod  <- [w_1^T psi_m,t, ..., w_M^T psi_m,t]^T   in R^M
        delta  <- clip(s_sh + s_mod, c_lo, c_hi)          in R^M
        c_eff  <- c_hat(x_t) * exp(delta)                 in R^M_{++}

        // (b) Drop-in Lagrangian scoring
        If pacer == 'pathwise':
            b_rem_t    <- max(B_rem / max(r_t, 1), 1e-8)
            lambda_eff <- clip(lambda * (b / b_rem_t)^1.5, 0, lambda_max)
        Else:
            lambda_eff <- lambda
        scores <- q_hat(x_t) - lambda_eff * c_eff

        // (c) Pathwise affordability mask (if enforce_hard_cap)
        If enforce_hard_cap:
            a_max <- max(B_rem - (r_t - 1) * c_fb, c_fb)
            aff   <- (c_eff <= 1.15 * a_max)
            If any(aff): scores[~aff] <- -1e18

        m_t <- argmax_{m in {1..M}} scores[m]

  4.  Invoke LLM m_t; observe ONLY realized dollar invoice c_t = c_{t, m_t} (ZERO quality label y_t!)
      C_cum <- C_cum + c_t

  5.  Compute label-free clipped log-billing residual:
      y_t <- clip( log( max(c_t, 1e-8) / max(c_hat_{m_t}(x_t), 1e-8) ), -B_y, B_y )

  6.  Alternating Hierarchical Bounded-Gram Update (Empirical-Bayes Gauss-Seidel):
      // (a) Shared prompt-context level
      y_sh_target <- y_t - w_{m_t}^T psi_m,t
      A_sh <- gamma_sh * A_sh + psi_t psi_t^T
      b_sh <- gamma_sh * b_sh + y_sh_target * psi_t
      If (t + 1) mod K_resolve == 0 or t < 20:
          Solve (A_sh + mu_sh * I_p) w_sh = b_sh

      // (b) Compact per-model level (selected model m_t only)
      y_m_target <- y_t - psi_t^T w_sh
      A_{m_t} <- gamma_m * A_{m_t} + psi_m,t psi_m,t^T
      b_{m_t} <- gamma_m * b_{m_t} + y_m_target * psi_m,t
      Solve (A_{m_t} + mu_m * I_{p_m}) w_{m_t} = b_{m_t}

  7.  Drop-in Dual Shadow-Price Update (bit-identical to base pacer):
      If pacer == 'pd_base':
          lambda <- clip(lambda + (eta / b_s) * ((c_t - b) / b_s), 0, lambda_max)
      Else if pacer == 'ema':
          e_ema  <- (1 - beta_ema) * e_ema + beta_ema * ((c_t - b) / b_s)
          lambda <- clip(lambda + (eta / b_s) * e_ema, 0, lambda_max)
      Else if pacer == 'pathwise':
          b_rem_next <- max((B - C_cum) / max(T - t - 1, 1), 1e-8)
          lambda <- clip(lambda + (eta / b_s) * ((c_t - b_rem_next) / b_s), 0, lambda_max)
──────────────────────────────────────────────────────────────────────────────────────────
```

### 7.2 Exact Computational & Memory Complexity Analysis

Every step of `BiCaR-Hier` decomposes into lightweight dense linear algebra on tiny fixed dimensions ($p = 19$, $p_m = 2$, $K_{\text{resolve}} = 5$, $M \in \{11, 14\}$):

| Operation | Exact Asymptotic Complexity | Concrete Production Cost ($p=19, p_m=2, K_{\text{resolve}}=5, M=14$) |
| :--- | :--- | :--- |
| Shared score $\psi_t^\top w_{\text{sh}}$ | $O(p)$ | $38$ FLOPs |
| Per-model scores $W_{\text{mod}} \psi_{m, t}$ | $O(M p_m)$ | $56$ FLOPs |
| Calibration `exp` + Lagrangian `argmax` | $O(M)$ | $\approx 70$ ops |
| Shared Gram update $A_{\text{sh}}, b_{\text{sh}}$ | $O(p^2)$ | $\approx 760$ FLOPs ($p^2 = 361$) |
| Selected-model Gram update $A_{m_t}, b_{m_t}$ | $O(p_m^2)$ | $\approx 12$ FLOPs ($p_m^2 = 4$) |
| Amortized shared SPD solve (every $K_{\text{resolve}}$ steps) | $O(p^3 / K_{\text{resolve}})$ | $\frac{2}{3} p^3 / 5 \approx 915$ FLOPs LU ($\approx 457$ Cholesky; $p^3 = 6{,}859$) |
| Per-model $2 \times 2$ SPD solve | $O(p_m^3)$ | $< 15$ FLOPs ($p_m^3 = 8$) |
| Dual shadow-price update | $O(1)$ | $< 10$ FLOPs |
| **Total Amortized Per-Query Time** | **$O\!\left(p^2 + M p_m + \dfrac{p^3}{K_{\text{resolve}}} + p_m^3\right)$** | **$< 2{,}000$ FLOPs/query (sub-millisecond CPU latency)** |
| **Persistent State Memory** | **$O(p^2 + M p_m^2)$** | $361 + 56 = 417$ `float64` values ($\approx 3.3\,\text{KB}$ RAM) |

Because a single LLM API round-trip takes $100\text{–}5{,}000\,\text{ms}$, BiCaR's sub-millisecond CPU overhead is negligible ($< 0.1\%$ of inference latency), and its $O(p^2 + M p_m^2)$ memory footprint is constant in the stream horizon $T$.

---

## 8. Exact Observed Numerical Verification (`seed=42, n_mc=40000`)

To verify Observation 1, Theorem 1, Proposition 2, and Proposition 4 numerically with zero approximation error, we execute `verify_bicar_theorems_numerically(seed=42, n_mc=40000)` from `src/theory/hijacking_theory.py` (retaining legacy dictionary keys `thm1a_*`, `thm1b_*`, `thm2a_*`, `thm3_*` for backward test compatibility).

### 8.1 Exact Synthetic Monte Carlo Specification

- **Portfolio & Sample Size:** $N_{\text{MC}} = 40{,}000$ queries ($20{,}000$ ID, $20{,}000$ OOD), $M = 3$ models (`cheap`, `mid`, `frontier`) with baseline predicted costs $\hat{c}_{\text{base}} = [0.10, 0.40, 1.00]$ jittered independently by $\mathrm{Unif}(0.85, 1.15)$.
- **Query Difficulty & True Quality:** $u \sim \mathrm{Unif}(0, 1)$, $q_0 = \mathrm{clip}(0.45 + 0.35(1-u), 0, 1)$, $q_1 = \mathrm{clip}(0.62 + 0.25(1-u) + 0.08u, 0, 1)$, $q_2 = \mathrm{clip}(0.72 + 0.24u, 0, 1)$, target budget $b = 0.45$.
- **Observation 1 Uniform Shift (`thm1a_*`):** $\rho_m(x) \equiv 3.0$ across all $40{,}000$ queries and all $3$ models at scaled budget $3b = 1.35$.
- **Theorem 1 & Proposition 2 Heterogeneous Shift (`thm1b_*`, `thm2a_*`):** $\rho_{\text{ID}} = [1.0, 1.0, 1.0]$ on the $20{,}000$ ID queries; $\rho_{\text{OOD}} = [1.0, 1.5, 4.0]$ on the $20{,}000$ OOD queries at budget $b = 0.45$.
- **Proposition 4 Stability Test (`thm3_*`):** $p = 6$, $\gamma = 0.99$, $\mu = 20.0$, $B_y = 2.5$, $\psi_t \sim \mathrm{Unif}([-1, 1]^6)$ ($R = \sqrt{6} \approx 2.449490$), $y_t \sim \mathrm{Unif}[-2.5, 2.5]$, $T = 1{,}000$ steps; unregularized RLS initialized at $P_0 = 0.25 I_6$ with last coordinate unexcited ($\psi_{t, 6} = 0$).

### 8.2 Exact Observed Verification Table

All numerical entries below are **exact observed outputs** of `verify_bicar_theorems_numerically(seed=42, n_mc=40000)`:

| Theorem | Metric Key (`hijacking_theory.py`) | Exact Observed Value | Theoretical Prediction / Analytical Check | Status |
| :--- | :--- | ---: | :--- | :---: |
| **Obs 1** (`thm1a_*`) | `thm1a_uniform_kkt_gap` | `0.000000000000` | Exact $0$ under $\rho \equiv 3.0$ | Verified |
| **Obs 1** (`thm1a_*`) | `thm1a_lambda_scale_ratio` | `3.000000000000` | Exact $\tilde{\lambda} / \lambda^* = \kappa = 3.0$ | Verified |
| **Thm 1** (`thm1b_*`) | `thm1b_het_q_uncalibrated` | `0.763260245042` | Best feasible uncalibrated scalar router | Verified |
| **Thm 1** (`thm1b_*`) | `thm1b_het_q_kkt_calibrated` | `0.783929190976` | Exact KKT-calibrated router at same $b = 0.45$ | Verified |
| **Thm 1** (`thm1b_*`) | `thm1b_het_kkt_gap` | `+0.020668945934` | Strictly positive $\Delta Q_{\text{KKT}} > 0$ ($+2.07\text{ pp}$) | Verified |
| **Prop 2** (`thm2a_*`) | `thm2a_lam_idonly` | `0.315997668947` | Pure-ID optimal shadow price $\lambda_{\text{ID}}^*$ | Verified |
| **Prop 2** (`thm2a_*`) | `thm2a_lam_het_uncalibrated` | `0.427749644225` | $\lambda_{\text{mix}} > \lambda_{\text{ID}}^*$ ($+35.36\%$ inflation) | Verified |
| **Prop 2** (`thm2a_*`) | `thm2a_id_starvation_uncalibrated` | `0.046692177353` | Strictly positive ID starvation ($-4.67\text{ pp}$ ID quality) | Verified |
| **Prop 2** (`thm2a_*`) | `thm2a_id_recovery_by_calibration` | `+0.061488120932` | $+6.15\text{ pp}$ ID gain from exact billing calibration | Verified |
| **Prop 4** (`thm3_*`) | `thm3_bounded_gram_max_norm` | `0.438548810344` | Strictly below theoretical envelope ($69.8\times$ margin) | Verified |
| **Prop 4** (`thm3_*`) | `thm3_theoretical_upper_bound` | `30.618621784790` | Exact $\frac{B_y R}{\mu(1-\gamma)} = \frac{2.5\sqrt{6}}{20 \times 0.01} = 12.5\sqrt{6}$ | Verified |
| **Prop 4** (`thm3_*`) | `thm3_unbounded_rls_max_eig_after_1000` | `5790.891275897701` | Exact $0.25 \cdot (0.99)^{-1000} = 5790.891275897705$ ($23{,}164\times$ growth) | Verified |

**Key Quantitative Takeaways from the Verification Table:**
1. **Exactness of Observation 1, Proposition 2, and Corollary 4.1:** `thm1a_uniform_kkt_gap` is identically `0.0`, `thm1a_lambda_scale_ratio` is identically `3.0`, and `thm3_unbounded_rls_max_eig_after_1000` (`5790.891275897701`) matches the closed-form analytical formula $0.25 \cdot 0.99^{-1000} = 5790.891275897705$ to $15$ significant digits.
2. **Magnitude of Heterogeneous Blindness:** Even with *perfect* true quality oracle knowledge ($Q_{\text{true}}$ used directly for routing!) and an *oracle-tuned* scalar $\lambda$ found via 45-step bisection, heterogeneous billing blindness alone forfeits **$2.07\text{ pp}$** overall quality and inflicts **$4.67\text{ pp}$** ID starvation.
3. **Budget-Reallocation Dividend:** Calibrating billing costs yields **$+6.15\text{ pp}$** ID quality recovery—exceeding the $4.67\text{ pp}$ starvation drop by $+1.48\text{ pp}$—because pricing OOD frontier calls accurately at $4\times$ redirects budget from inefficient OOD frontier queries into high-efficiency ID queries.

---

## 9. Explicit Scope Assumptions, Proof Limitations & Viva Defense Notes

To maintain strict scientific integrity and full defensibility during an M.Tech thesis viva, we explicitly delineate the boundary conditions under which each theoretical guarantee holds and where irreducible residual gaps remain.

### 9.1 Relative Quality-Ranking Assumption (Observation 1, Theorem 1, Proposition 2)
Observation 1, Theorem 1, and Proposition 2 isolate *ex-ante cost miscalibration* by assuming accurate quality predictions $\hat{q}_m(x) = q_m(x)$ (or preserved relative quality ordering across models). In real OOD deployments, total regret decomposes into a **billing-calibration gap** (solvable label-free via realized invoices $c_t$) and a **quality-shift ranking gap** (irreducible without online quality labels $y_t$). Whenever an OOD domain causes severe capability inversion across models (where $\hat{q}_m(x)$ ranks the wrong model highest), BiCaR strictly solves the cost-shift component while leaving the label-free-unobservable quality-ranking gap intact.

### 9.2 Irreducible Latent Reasoning-Length Variance (`o3-mini` on `GPQA`/`MATH`)
`BiCaR-Hier` predicts the log-billing ratio from deterministic ex-ante prompt features $\psi(x) \in \mathbb{R}^{19}$. For latent chain-of-thought reasoning models such as `openai-o3-mini` on hard reasoning benchmarks (`GPQA`, `MATH`), realized billing cost depends strongly on stochastic internal thinking tokens whose length cannot be fully predicted from surface or TF-IDF prompt features alone. Formally, decomposing $\log \rho_m(x) = f_m(\psi(x)) + \varepsilon_{m}(x)$ where $\mathbb{E}[\varepsilon_m(x) \mid \psi(x)] = 0$ and $\mathrm{Var}(\varepsilon_m(x) \mid \psi(x)) = \sigma_m^2(\psi(x)) > 0$:
- Even an oracle ex-ante calibrator knowing $f_m(\psi(x))$ cannot eliminate the irreducible conditional variance $\sigma_m^2(\psi(x))$;
- Moreover, exponentiating a conditional log-mean introduces a Jensen level factor $\mathbb{E}[\exp(\varepsilon_m) \mid \psi] \ge 1$ (e.g., $\exp(\sigma_m^2 / 2)$ under log-normal noise), which can leave residual cost-level bias on heavy-tailed reasoning domains.

### 9.3 Parametric Bias-Variance Trade-off in Compact Context Representations
`BiCaR-Hier` intentionally constrains the shared calibrator to $p = 19$ linear features (intercept + 10 surface cues + top-8 SVD components) and the per-model calibrator to $p_m = 2$ features (intercept + standardized `non_ascii_ratio`). This yields fast convergence within $T = 1{,}500$ queries and tight variance control even for rarely chosen models, at the cost of approximation bias if a model experiences a non-linear billing shift driven by a prompt feature *outside* `pm_cols = (3,)` (e.g., model-specific differential pricing on code vs. math tokens that differs from the shared trend).

### 9.4 Exact Scope of Proposition 4 Under Coupled Alternating Gauss-Seidel Updates & `BiCaR-Hier-Clip` Closure
In `src/routing/bicar.py` (lines 225–257; `src/routing/bicar.py` lines 260–262 implement `pd_base` updates), archived `BiCaR-Hier` performs alternating Gauss-Seidel updates:
- `target_sh = y_r - w_m[m_t]^T psi_m` (for `A_sh, b_sh`), and
- `rem_y = y_r - psi^T w_sh` (for `A_m[m_t], b_m[m_t]`).

Strict mathematical precision requires noting two facts:
1. **Unconditional Spectral Conditioning (All Modes):** Because $A_{\text{sh}, t} \succeq 0$ and $A_{m, t} \succeq 0$ depend only on $\psi_t, \psi_{m, t}$, the spectral lower bounds $\lambda_{\min}(A_{\text{sh}, t} + \mu_{\text{sh}} I_p) \ge \mu_{\text{sh}} = 30.0$ and $\lambda_{\min}(A_{m, t} + \mu_m I_{p_m}) \ge \mu_m = 15.0$, as well as the uniform condition-number bounds (Proposition 4, Parts 1–2), hold **unconditionally for all $t \ge 1$**.
2. **Closed-Form Norm Envelope Closure (`BiCaR-Hier-Clip`, `src/routing/baselines.py`):** Clipping both cross-residuals to $[-B_y, B_y]$ (`target_sh = np.clip(..., -clip_y, clip_y)`, `rem_y = np.clip(..., -clip_y, clip_y)`) closes Proposition 4's uniform norm bound unconditionally for **both** coupled blocks while matching unclipped `BiCaR-Hier` within `< 0.01 pp` across all `3,255` paired rescue runs (`90%–100%` exact `0.00000 pp` match). It is strictly a **zero-cost mathematical soundness closure**, not an accuracy improvement.

### 9.5 Temporal Autocorrelation Under Non-Stationary Burst Schedules
Part (2) of Theorem 1 proves that *every* adaptive scalar pacer $\{\lambda_t\}$ suffers the exact same impossibility lower bound on i.i.d. mixed streams (`mixed_uniform`), where $\lambda_t \perp x_t$. On strongly block-autocorrelated streams (`ood_front_burst`, `ood_mid_burst`), an uncalibrated scalar pacer can partially correlate $\lambda_t$ with the active temporal block (acting as a lagging proxy for the OOD indicator), slightly narrowing the pure query-heterogeneity gap mid-burst. However, it still incurs (i) severe burst-onset overspend before $\lambda_t$ ramps up, (ii) post-burst ID starvation while $\lambda_t$ slowly decays, and (iii) irreducible within-block KKT regret whenever $\rho_m$ varies across models (e.g., $\rho_{\text{OOD}} = [1.0, 1.5, 4.0]$ or single-model API price shocks).

### 9.6 Passive Bandit Observability (Asymmetric Price-Cut Blindness) & Soft Reserve Guard
- **Asymmetric passive observability:** Online receipt-only calibrators never force exploration of unchosen arms. While they rapidly detect price *hikes* on currently selected arms, they are structurally blind to price *cuts* on previously expensive arms that are no longer routed to—causing all passive calibrators to lose `-0.08` to `-0.71 pp` (`Receipt-Scalar` `-0.082 pp`) vs `PD-Base` on `S2A token_multi_provider_revision` while oracle `TrueC-PD` gains `+0.995 pp`.
- **Soft ex-ante reserve guard (Proposition 5):** `OPT(b)` is a fractional LP relaxation. Over finite $T$, deterministic routing incurs $O(1/T)$ integrality slack, and because realized bills $c_t$ are revealed ex-post, the pathwise reserve guard (`B_rem <= (r_t - 1)c_fb + 0.5 c_fb`, `1.15x` slack) acts as a **soft ex-ante reserve guard** rather than a strict hard cap—still permitting single-call tail breaches (`1.084x` S2A, `1.106x` S2B, `1.686x` AutoBench, `1.023x` even for `TrueC-PD`).
