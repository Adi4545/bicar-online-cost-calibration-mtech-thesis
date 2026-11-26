# Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength

**[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]**  
*[Department / Institution — TO BE COMPLETED BY CANDIDATE / SUPERVISOR]*  
M.Tech Computer Science / Artificial Intelligence Research Manuscript  
November 26, 2026

---

## Abstract

Production large language model (LLM) gateways route incoming prompts across model portfolios whose per-query API costs span two orders of magnitude ($72\times$ to $352\times$), subject to cumulative dollar budgets. While offline routers fail whenever prompt domains or API prices shift, recent online budget-paced routers assume that ground-truth quality labels arrive after every request. Real-world serving gateways rarely observe online quality labels, yet every API completion returns exact token counts and realized dollar bills. We prove that running standard primal–dual, exponential moving average, or pathwise budget pacers label-free exposes them to *heterogeneous cost-shift blindness*: a scalar shadow price absorbs uniform global scaling (Observation 1), but incurs strictly positive asymptotic regret whenever realized-to-predicted cost ratios vary across models or prompt domains (Theorem 1). This mismatch triggers cross-slice starvation, concavity-driven oscillation loss, and unavoidable single-call budget tail breaches under heavy-tailed reasoning bills (Propositions 2–5). Across 25,385 routing streams spanning SPROUT, RouterBench, strictly blind external FusionBench, and AutoBench-2026-10 under clustered Holm–Bonferroni inference, we compare three sub-millisecond receipt-only calibrators. Although hierarchical contextual calibration (`BiCaR-Hier`) reduces log-cost error most broadly, simpler per-model exponential smoothing (`EWMA-PM`) outperforms `BiCaR-Hier` on routing accuracy across 8 of 9 isolated tariff-shock models ($p = 0.012$) and blind mixed-domain shifts. We trace this reversal analytically to slower forgetting and $43.4\%$ alternating-update shared-intercept spillover. These results define a practical two-regime deployment rule—per-model EWMA for tariff drift and shared linear calibration (`BiCaR-Shared`, $1.69\,\text{ms/query}$ end-to-end versus $19.84\,\text{ms/query}$ for gradient-boosted trees) for shared prompt-structure shifts—bounded by nonlinear backbone capacity, passive price-cut blindness, inverted reasoning cost–quality correlation, and heavy-tailed single-call overruns.

---

## 1. Introduction

Serving gateways that manage multiple large language models (LLMs) must balance answer quality against strict operating budgets. Modern model pools combine inexpensive open-weight endpoints, mid-tier chat models, and costly long-reasoning models (LRMs). Across major benchmarks, mean per-query API cost spans $72.0\times$ on RouterBench [1], $119.0\times$ on SPROUT [5], and $352.5\times$ across 20 frontier models in AutoBench-2026-10. Offline routers learn predictors of each model's quality and cost, then select a fixed tradeoff penalty $\lambda$ on historical validation data [2, 3, 4, 5, 11]. That static calibration breaks down whenever deployment conditions change. When out-of-distribution (OOD) prompts generate longer answers, when few-shot templates inflate input length, or when providers revise API tariffs mid-flight, static routers exhaust their budgets early and collapse into cheapest-model fallback on $27.2\%$ to $40.6\%$ of requests.

Online budget pacers avoid early exhaustion by adjusting a dynamic per-dollar penalty—the *dual shadow price* $\lambda_t$—using realized spend feedback from prior queries [18, 19, 21, 24]. Whenever spending runs ahead of target, $\lambda_t$ rises and steers traffic toward cheaper models; when budget slack grows, $\lambda_t$ relaxes. Existing online budget-paced routers, however, assume that ground-truth quality or preference labels $y_t$ arrive after each request [18, 19, 20, 21]. In production multi-tenant gateways, online correctness labels are rarely available, and running automated LLM judges adds steep latency and evaluation bias. By contrast, *every API completion returns exact token counts and the realized dollar invoice $c_t$ immediately and free of charge*.

This asymmetry defines the **label-free online budget-constrained routing** problem. Quality and cost predictors $(\hat{q}_m(x), \hat{c}_m(x))$ are trained offline on historical in-distribution (ID) prompts and frozen before deployment. Before invoking an LLM (*ex-ante*), the router sees only the prompt $x_t$ and its frozen predictions. After completion (*ex-post*), the router sees only the realized dollar bill $c_t$ of the selected model $m_t$, with zero online quality labels. The simplest label-free strategy drops quality updates from an online pacer, choosing $m_t = \arg\max_m [\hat{q}_m(x_t) - \lambda_t \hat{c}_m(x_t)]$ and updating $\lambda_t$ solely from realized spend residuals $c_t - b$.

In this work, we show that label-free scalar pacing suffers from a fundamental geometric failure we call **Heterogeneous Cost-Shift Blindness**. Across 10 leave-one-domain-out (LODO) folds—where an entire prompt category is held out during offline training—the realized-to-predicted cost ratio $\rho_m(x) = c_m(x)/\hat{c}_m(x)$ does not move uniformly. Instead, median per-model OOD ratios span $0.29\times$ to $12.03\times$ (Figure 1b). Short code prompts (MBPP, median 87 characters) trigger long outputs that underprice bills by $4.11\times$ to $12.03\times$. Long factual-QA contexts (RAGBench, median 3,034 characters) yield terse answers that overprice bills by $0.32\times$ to $0.74\times$. Chinese–Japanese–Korean (CJK) prompts trigger byte-fallback tokenization differences across models, and mid-stream API price hikes multiply one model's cost by $3\times$ to $5\times$ while leaving competitors unchanged. A single scalar shadow price $\lambda_t$ can absorb a uniform shift cleanly, but it cannot simultaneously correct opposite mispricings across models or interleaved prompt slices.

![Figure 1: (a) Online Billing-Calibrated Routing (BiCaR) label-free loop: ex-ante cost estimates are multiplicatively calibrated from realized dollar invoices before entering any drop-in budget pacer, with zero online quality labels. (b) Realized-to-predicted cost ratios span 0.29x to 12.03x across 10 held-out domains (inter-model spread up to 3.90x), contrasting sharply with the uniform 4.87x to 4.94x RouterBench 0-to-5-shot shift (1.43% spread).](../results/figures/fig1_architecture_kkt_geometry.png)

To investigate how far lightweight, receipt-only online calibration can solve this failure—and where it reaches hard structural limits—we ask four research questions:

- **RQ1 (Theory):** Under what conditions does label-free scalar pacing remain optimal versus incur irreducible Karush–Kuhn–Tucker (KKT) regret, and can any ex-ante routing mask enforce a strict hard spending cap under heavy-tailed reasoning bills?
- **RQ2 (Model Complexity vs. Simplicity):** Does hierarchical contextual calibration (`BiCaR-Hier`) outperform simpler per-model exponential smoothing (`EWMA-PM`) and shared contextual linear calibration (`BiCaR-Shared`) on downstream routing accuracy across blind domain shifts and API tariff shocks?
- **RQ3 (Predictor Strength & Regime Structure):** How do offline predictor capacity (fast linear Ridge versus nonlinear gradient-boosted trees) and residual variance structure govern whether online billing calibration improves routing quality?
- **RQ4 (Operational Boundaries & Stability):** What causes long-horizon online estimators to diverge numerically, and which deployment conditions fundamentally defeat passive receipt-only calibration?

Our study makes three primary contributions:

1. **Structural Theory of Label-Free Billing Shift (Section 3):** We prove an exact dichotomy between uniform scalar invariance (Observation 1) and heterogeneous KKT impossibility for static and interleaved-stream adaptive pacers (Theorem 1), alongside symmetric cross-slice starvation (Proposition 2), oscillation loss (Proposition 3), prior-art-credited discounted-ridge stability versus recursive least squares (RLS) wind-up (Proposition 4), and ex-ante hard-cap impossibility (Proposition 5).
2. **Mechanistic Diagnosis of Hierarchical Calibration Failure (Sections 4 and 6.3):** Evaluating 25,385 streams under clustered Holm–Bonferroni testing reveals that simpler `EWMA-PM` beats coupled `BiCaR-Hier` on routing accuracy across tariff shocks (8 of 9 models, $p = 0.012$) and blind external mixed-domain shifts. We prove analytically that alternating Gauss–Seidel updates slow shock tracking by $3.1\times$ to $3.4\times$ and leak $43.4\%$ of a single model's price hike onto every unchanged model.
3. **Regime-Boundary Deployment Map and Four Failure Limits (Sections 5–7):** Combining 2-way Analysis of Variance (ANOVA), blind external FusionBench validation, and single-threaded CPU timing yields a clear operating rule—`EWMA-PM` for tariff drift and `BiCaR-Shared` with fast linear backbones ($1.69\,\text{ms/query}$, $11.7\times$ faster than trees) for shared prompt-structure shifts—together with four empirical negative boundaries.

The rest of the paper is organized as follows. Section 2 situates our work along three assumption axes. Section 3 develops the theoretical framework, and Section 4 introduces the receipt-only calibration family. Section 5 details our four-study protocol and clustered statistical inference. Section 6 presents empirical results, root-cause proofs, and negative boundaries, and Section 7 synthesizes practical deployment guidance and limitations.

---

## 2. Related Work and Positioning

Prior research on cost-aware LLM routing divides cleanly along three operational axes: whether tradeoff weights adapt online to cumulative budgets, whether online adaptation requires ground-truth quality labels, and whether cost estimators remain numerically stable under sparse non-stationary features (Table 1).

### Offline Multi-LLM Routing, Cascades, and Uncertainty Calibration

Early serving systems demonstrated that routing or cascading across cheap and frontier models saves substantial cost without sacrificing average accuracy, pioneered by FrugalGPT [7] and AutoMix [6]. Standardized multi-model benchmarks—RouterBench [1], SPROUT [5], FusionBench [35], and LLMRouterBench [10]—accelerated supervised routers including Hybrid LLM [3], RouteLLM [2], unified routing–cascading [4], Universal Model Routing [9], OmniRouter [11], and minimax-optimal CARROT [5]. Recent extensions analyze offline strong-model overpayment (EquiRouter [46]) and provider-side Stackelberg pricing games (PriLLM [48]). A parallel line calibrates quality uncertainty or selective-classification risk through confidence tokens [8], standard-versus-reasoning routing (CP-Router [13]), risk-aware RACER [14], calibrated cascades (UCCI [15]), dependence-aware conformal routing (CopRoute [16]), and deployment-commitment auditing (MARC [17]). Because these client-side methods fix cost predictors and tradeoff multipliers before deployment, none close the loop on realized post-call bills when prompt domains or API tariffs shift.

### Online Budget-Paced Allocation and Label-Free Routing

Online resource allocation draws on stochastic [23], contextual [41], adversarial [25], and non-stationary [26] Bandits with Knapsacks (BwK), as well as dual mirror descent [24] and budget-paced autobidding [27]. Recent LLM routers adapt these controllers to cumulative token budgets: PILOT [18] and BaRP [47] pair contextual bandits with preference feedback; ParetoBandit [19] uses EMA-smoothed primal–dual pacing; Anjarlekar et al. [20] enforce chance constraints with online preference learning; ADP-HT [21] introduces pathwise remaining-budget pacing with tail-cost learning; Zhai et al. [22] optimize constrained test-time compute for reasoning models; and DR-Sparse [43], WISERouter [44], and SLARouter [45] learn online from shadow audits, reward means, or binary user satisfaction signals. Every one of these online budget routers assumes online correctness, reward, or satisfaction labels $y_t$.

In the label-free regime, Smoothie [12] routes without quality labels by combining candidate completions via weak-supervision latent modeling, without cumulative budget pacing or online cost calibration. Concurrent work by Chen et al. [42] adopts online exponential moving average token calibration inside a vLLM serving pool. Building on this label-free setting, our contribution isolates the KKT geometry of heterogeneous cost shifts, explains analytically why hierarchical coupling loses to simple per-model smoothing under price drift, and maps exact deployment boundaries across predictor strengths.

### Dataset Shift, Regularized Recursive Estimation, and Additive Backfitting

Predictive models degrade sharply under distribution shift [29, 30], motivating geometric OOD detection [31, 32] and disciplined selective-classification evaluation [33]. For online linear estimation itself, we build directly on classical system identification and bandit theory. Adaptive control theory established decades ago that unregularized forgetting-factor RLS suffers exponential covariance wind-up whenever input features lack persistency of excitation [50, 55, 57]. Classical remedies include variable and directional forgetting [49, 51, 52], exponentially reset or leaky regularization—EFRA [37], $\sigma$-modification [56], Leaky RLS [53], and GF-RLS [38]—discounted linear bandit ridge regression (D-LinUCB [36]), covariance shrinkage [28], and factorized UD/QR covariance updates [54, 58]. Similarly, combining shared and per-arm linear terms in `BiCaR-Hier` parallels Hybrid LinUCB [39] and additive backfitting [40]—a classical connection that directly explains its alternating-update intercept spillover during single-model price shocks.

| Routing Paradigm | Representative Works | Online Budget Pacing | Label-Free Online | Online Cost Calibration | Regime & Stability Analysis |
|---|---|:---:|:---:|:---:|:---:|
| Offline Routers & Cascades | FrugalGPT [7], RouteLLM [2], CARROT [5], OmniRouter [11] | No | N/A | No | Offline Pareto only |
| Risk & Uncertainty Routers | CP-Router [13], RACER [14], UCCI [15], MARC [17] | No | Partial | No | Offline risk bounds |
| Online Labeled BwK Routers | PILOT [18], ParetoBandit [19], ADP-HT [21], WISERouter [44] | Yes | No | Labeled | Regret with online $y_t$ |
| Label-Free Consensus / Pool EMA | Smoothie [12], Chen et al. [42] | Pool only | Yes | Unbudgeted / EMA | Serving throughput |
| **This Work (`BiCaR` Study)** | **KKT Theory + `EWMA-PM` / `BiCaR-Shared` / `BiCaR-Hier`** | **Yes (drop-in)** | **Yes (100%)** | **Receipt-only** | **KKT + ANOVA + 4 Limits** |

*Table 1: Positioning of this study along operational assumption axes relative to prior multi-LLM routing literature.*

---

## 3. Theoretical Framework: Heterogeneous Cost-Shift Blindness

Before presenting formal statements, consider the physical serving loop. Prompts arrive one by one over a horizon of $T$ requests under a total dollar budget $B = Tb$. Before calling any model, offline predictors estimate each candidate model's answer quality $\hat{q}_m(x_t)$ and dollar cost $\hat{c}_m(x_t)$. The router selects one model $m_t$, sends the prompt, and receives the answer together with the exact dollar bill $c_t$. It never sees whether the answer was correct online, nor what unchosen models would have charged. Table 2 summarizes our collision-free notation.

| Symbol | Meaning | Symbol | Meaning |
|---|---|---|---:|
| $\mathcal{M} = \{1,\dots,M\}$ | Candidate LLM portfolio; $m_0$ cheapest fallback | $\rho_m(x) = c_m(x)/\hat{c}_m(x)$ | Realized-to-predicted billing ratio |
| $q_m(x), \hat{q}_m(x) \in [0,1]$ | True and ex-ante predicted answer quality | $\delta_m(x) = \ln \rho_m(x)$ | True log-billing residual (in nats) |
| $c_m(x), \hat{c}_m(x) > 0$ | Realized and ex-ante predicted dollar cost | $z_t \in [-B_z, B_z]$ | Clipped observed log-billing residual |
| $y_t$ | Unobserved online correctness label (never used) | $\psi_t \in \mathbb{R}^{19},\; \psi_{m,t} \in \mathbb{R}^{2}$ | Shared ($d_{\mathrm{sh}}=19$) and per-model ($d_m=2$) cues |
| $b > 0,\; B = Tb$ | Per-query and total horizon dollar budget | $A_{\mathrm{sh}}, g_{\mathrm{sh}}, w_{\mathrm{sh}}$ | Discounted Gram matrix, RHS vector, weights |
| $\mathrm{Spend}/B = C_{\mathrm{cum}}/B$ | Realized cumulative spend divided by total budget | $\gamma, \mu$ | Forgetting factor and undecayed ridge anchor |
| $\lambda_t \ge 0,\; \eta > 0$ | Dual shadow price and dual pacing step size | $\kappa_{\mathrm{sh}}, \kappa_m$ | Steady-state shrinkage products $(1-\gamma)\mu$ |
| $n_{\mathrm{rem},t} = T - t$ | Queries remaining from step $t$ onward | $r_S$ | Spearman rank correlation coefficient |

*Table 2: Standardized, collision-free mathematical notation used throughout the paper.*

Let $\mathcal{F}_{t-1} = \sigma(\{(x_s, m_s, c_{s, m_s})\}_{s=1}^{t-1})$ denote the history available before query $t$ arrives—past prompts, chosen models, and realized dollar bills, with no future peek and no quality labels. A label-free policy selects $m_t \in \mathcal{M}$ using only $\mathcal{F}_{t-1}$ and the current prompt $x_t$.

### 3.1 Exact 1D Convex Dual Benchmark

*Intuition.* Suppose an offline oracle knows every query's true quality and true bill in advance and wants to maximize total accuracy within total budget $B$. Finding the optimal routing across $T$ queries looks like a massive optimization problem, yet because only one scalar budget links all queries, it collapses to choosing a single "bang-for-the-buck" cutoff $\lambda^*$. At that cutoff, every query simply picks the model maximizing $(\text{quality} - \lambda^* \cdot \text{cost})$.

Formally, let $c_{\min} = \frac{1}{T}\sum_{t=1}^T \min_m c_{t,m}$ and define the offline fractional linear program (LP) over per-query probability distributions $p_t \in \Delta_M$:

$$\mathrm{OPT}(b) := \max_{\{p_t \in \Delta_M\}_{t=1}^T} \left\{ \frac{1}{T}\sum_{t=1}^T \sum_{m=1}^M p_{t,m} q_{t,m} \;\middle|\; \frac{1}{T}\sum_{t=1}^T \sum_{m=1}^M p_{t,m} c_{t,m} \le b \right\}. \tag{1}$$

**Proposition 1 (Exact 1D Convex Dual of $\mathrm{OPT}(b)$).** *For every feasible budget $b \ge c_{\min}$, Equation (1) satisfies strong duality:*

$$\mathrm{OPT}(b) = \min_{\lambda \ge 0} h(\lambda; b), \qquad h(\lambda; b) := \lambda b + \frac{1}{T}\sum_{t=1}^T \max_{m \in \mathcal{M}}\big(q_{t,m} - \lambda c_{t,m}\big), \tag{2}$$

*where $h(\lambda; b)$ is convex and piecewise linear in $\lambda$ and attains its minimum at a finite $\lambda^* \ge 0$. Because one scalar budget couples $T$ simplex blocks, an optimal basic solution is deterministic on at least $T - 1$ queries (integrality gap $O(1/T)$). For a query distribution $x \sim \mathcal{P}$ satisfying Slater's strict feasibility condition $b > \mathbb{E}[\min_m c_m(x)]$, the population frontier $Q^*(b) = \inf_{\lambda \ge 0}\{\lambda b + \mathbb{E}_x[\max_m(q_m(x) - \lambda c_m(x))]\}$ is attained by policy $\Pi^*$ and dual price $\lambda^* \ge 0$ if and only if they satisfy pointwise Lagrangian maximality, budget feasibility, and complementary slackness.*

### 3.2 Uniform Scalar Invariance Versus Heterogeneous KKT Impossibility

*Intuition.* Before proving when scalar pacing breaks down, we ask when it succeeds effortlessly. Suppose every prompt and every model suddenly costs $5\times$ more than predicted (for instance, because every prompt wraps five identical few-shot examples). Changing all prices by the same factor merely changes currency units: multiplying the shadow price $\lambda$ by $5$ restores the exact same model choice on every query.

**Observation 1 (Uniform Cost-Shift Scalar Invariance).** *Assume accurate ex-ante quality predictions ($\hat{q}_m = q_m$), an almost-everywhere unique maximizer at $\lambda^*$, a non-saturating dual ceiling ($\tilde{\lambda} < \lambda_{\max}$), and a globally uniform billing multiplier $\rho_m(x) \equiv \alpha > 0$ (so $c_m(x) = \alpha \hat{c}_m(x)$ for all $x, m$). Setting $\tilde{\lambda} = \alpha \lambda^*$ preserves identical pointwise maximizers $\arg\max_m \{q_m(x) - \tilde{\lambda}\hat{c}_m(x)\} = \arg\max_m \{q_m(x) - \lambda^* c_m(x)\}$, gives dual equivalence $\tilde{h}(\alpha\lambda; b) = h(\lambda; b)$, and incurs zero asymptotic KKT regret ($\Delta Q_{\mathrm{KKT}}^{\mathrm{unif}} = 0$).*

*Intuition for Theorem 1.* Think of the shadow price $\lambda_t$ as a single global volume knob penalizing expensive models. Now suppose short code prompts cost $6\times$ more than predicted (because answers are long), while long factual-QA prompts cost $2\times$ less than predicted (because answers are brief). Turning $\lambda_t$ upward fixes the code prompts, but makes factual-QA prompts look artificially overpriced. Turning $\lambda_t$ downward fixes factual QA, but lets code prompts burn the budget. When both prompt types arrive interleaved—or when one model triples in price while rivals stay flat—no single scalar value can align both decisions simultaneously.

To formalize this geometry, define the *supporting-hyperplane gap* $\Delta_{\mathrm{Lag}}(x, m; \lambda^*) := \max_k (q_k(x) - \lambda^* c_k(x)) - (q_m(x) - \lambda^* c_m(x)) \ge 0$. Geometrically, a slope-$\lambda^*$ tangent line touches the top of the query's true quality–cost envelope, and $\Delta_{\mathrm{Lag}}$ measures how far below that optimal tangent line model $m$ sits. By strong duality (Lemma 1 in Appendix A), *every* budget-feasible policy $\Pi$ obeys the exact regret identity

$$Q^*(b) - \mathbb{E}_x\big[\langle \Pi(x), q(x) \rangle\big] = \lambda^*\big(b - \mathbb{E}_x[\langle \Pi(x), c(x) \rangle]\big) + \mathbb{E}_x\left[\sum_{m=1}^M \Pi_m(x)\,\Delta_{\mathrm{Lag}}(x, m; \lambda^*)\right]. \tag{3}$$

For any model pair $(i, j)$ with $\hat{c}_j(x) > \hat{c}_i(x)$, let $r_{i \to j}^{\mathrm{hat}}(x) := (q_j(x) - q_i(x))/(\hat{c}_j(x) - \hat{c}_i(x))$ denote the *perceived* quality gain per predicted dollar. An uncalibrated scalar router ranks models using $q_m(x) - \lambda \hat{c}_m(x) = q_m(x) - (\lambda/\rho_m(x))c_m(x)$, warping the supporting slope unevenly across queries and models.

**Theorem 1 (Heterogeneous Cost-Shift KKT Impossibility and Mixing Scope).** *Assume $\hat{q}_m = q_m$ and a binding budget $b \in (c_{\min}, c_{\max}^{\mathrm{opt}})$ with $\lambda^* > 0$. Suppose $\rho_m(x)$ exhibits active-boundary heterogeneity: there exist measurable positive-probability regions $\mathcal{S}_{\mathrm{low}}, \mathcal{S}_{\mathrm{high}} \subseteq \mathcal{X}$, margin $\varepsilon > 0$, and thresholds $0 < \tau_{\mathrm{low}} < \tau_{\mathrm{high}}$ such that:*
1. *For every $x \in \mathcal{S}_{\mathrm{low}}$, some upgrade pair $(i,j)$ with $\hat{c}_j(x) > \hat{c}_i(x)$ has $j$ uniquely KKT-optimal ($\Delta_{\mathrm{Lag}}(x,m;\lambda^*) \ge \varepsilon$ for all $m \neq j$), yet $r_{i \to j}^{\mathrm{hat}}(x) \le \tau_{\mathrm{low}}$;*
2. *For every $x \in \mathcal{S}_{\mathrm{high}}$, some pair $(i',j')$ with $\hat{c}_{j'}(x) > \hat{c}_{i'}(x)$ has $i'$ uniquely KKT-optimal ($\Delta_{\mathrm{Lag}}(x,m;\lambda^*) \ge \varepsilon$ for all $m \neq i'$), yet $r_{i' \to j'}^{\mathrm{hat}}(x) \ge \tau_{\mathrm{high}}$.*

*Let $m_{\mathrm{uncal}}(x; \lambda) \in \arg\max_m \{q_m(x) - \lambda \hat{c}_m(x)\}$. Then:*
1. *(Static Scalar Impossibility)* *For every budget-feasible scalar $\lambda \ge 0$,*
   $$\Delta Q_{\mathrm{KKT}}(\lambda) := Q^*(b) - \mathbb{E}_x\big[q_{m_{\mathrm{uncal}}(x;\lambda)}(x)\big] \ge \varepsilon \min\big\{\mathbb{P}(\mathcal{S}_{\mathrm{low}}),\, \mathbb{P}(\mathcal{S}_{\mathrm{high}})\big\} > 0.$$
2. *(Adaptive Trajectory Impossibility on Mixed Streams)* *For every budget-feasible $\mathcal{F}_{t-1}$-measurable adaptive trajectory $\{\lambda_t\}_{t=1}^T$ on an i.i.d. stream $x_t \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{P}$ (where $\lambda_t \perp x_t$, holding operationally when regime run-length $L \ll 1/\eta$), with empirical multiplier distribution $\mathcal{L}$, $\Delta Q_{\mathrm{KKT}}(\mathcal{L}) \ge \varepsilon \min\{\mathbb{P}(\mathcal{S}_{\mathrm{low}}), \mathbb{P}(\mathcal{S}_{\mathrm{high}})\} > 0$.*

*Proof Sketch.* Partition $[0, \infty)$ at $\tau_{\mathrm{low}}$. If $\lambda > \tau_{\mathrm{low}}$, then $i$ strictly beats $j$ on $\mathcal{S}_{\mathrm{low}}$, forcing regret at least $\varepsilon\,\mathbb{P}(\mathcal{S}_{\mathrm{low}})$. If $\lambda \le \tau_{\mathrm{low}} < \tau_{\mathrm{high}}$, then $j'$ strictly beats $i'$ on $\mathcal{S}_{\mathrm{high}}$, forcing regret at least $\varepsilon\,\mathbb{P}(\mathcal{S}_{\mathrm{high}})$. Thus the lower bound holds uniformly for every $\lambda \ge 0$. Averaging over $\lambda \sim \mathcal{L}$ and $x \sim \mathcal{P}$ in either order via Fubini's theorem yields Part (2) whenever $\lambda_t \perp x_t$. (Full proof in Appendix A.)

*Operational Scope Boundary.* Part (2) requires $\lambda_t$ to be approximately independent of the incoming prompt domain $x_t$. When traffic arrives in long contiguous single-domain bursts ($L \gtrsim 1/\eta$), a scalar pacer can temporarily track the active block over time, narrowing pure domain-shift regret. Within-block *model-heterogeneous* shifts—such as an unannounced price hike on one model or per-model CJK tokenizer inflation—nevertheless preserve scalar impossibility even as $L \to \infty$.

### 3.3 Cross-Slice Starvation and Oscillation Loss

*Intuition.* When an uncalibrated pacer serves a mixed stream of ID and OOD prompts under a shared budget, the resulting error is not merely diffuse noise—it systematically transfers spending away from one traffic slice onto the other. If OOD prompts are unexpectedly expensive ($\rho_{\mathrm{OOD}} > \rho_{\mathrm{ID}}$), their hidden bills push $\lambda_t$ upward and starve normal ID prompts of strong models. Symmetrically, if OOD prompts are cheaper than predicted ($\rho_{\mathrm{OOD}} < \rho_{\mathrm{ID}}$), they appear artificially expensive and starve themselves.

**Proposition 2 (Symmetric Cross-Slice Starvation).** *Consider a mixed stream $\mathcal{P}_{\mathrm{mix}} = (1 - \pi_{\mathrm{OOD}})\mathcal{P}_{\mathrm{ID}} + \pi_{\mathrm{OOD}}\mathcal{P}_{\mathrm{OOD}}$ ($\pi_{\mathrm{OOD}} \in (0,1)$) under shared budget $b$, with $\hat{q}_m = q_m$ and distinct slice ratios $\rho_{\mathrm{ID}} \neq \rho_{\mathrm{OOD}}$. Let $C_s(\theta)$ and $Q_s(\theta)$ denote expected spend and quality on slice $s \in \{\mathrm{ID}, \mathrm{OOD}\}$ under true-cost slope $\theta$. Whenever calibrated $\lambda^* > 0$ and uncalibrated $\lambda_{\mathrm{mix}} > 0$ clear the budget tightly with strictly decreasing $C_s$ near $\lambda^*$, $\lambda^*$ lies strictly between $\theta_{\mathrm{ID}} = \lambda_{\mathrm{mix}}/\rho_{\mathrm{ID}}$ and $\theta_{\mathrm{OOD}} = \lambda_{\mathrm{mix}}/\rho_{\mathrm{OOD}}$. When $\rho_{\mathrm{OOD}} > \rho_{\mathrm{ID}}$ (e.g., MBPP, GSM8K), ID prompts lose at least $\lambda^*(C_{\mathrm{ID}}(\lambda^*) - C_{\mathrm{ID}}(\theta_{\mathrm{ID}})) > 0$; symmetrically, when $\rho_{\mathrm{OOD}} < \rho_{\mathrm{ID}}$ (e.g., RAGBench, Chinese-Eval, MMLU-Pro), OOD prompts lose at least $\lambda^*(C_{\mathrm{OOD}}(\lambda^*) - C_{\mathrm{OOD}}(\theta_{\mathrm{OOD}})) > 0$.*

*Intuition for Proposition 3.* Accuracy exhibits diminishing returns as budget rises (a concave frontier). Consequently, swinging wildly between overspending and underspending always produces lower average quality than pacing steadily at the same average spend.

**Proposition 3 (Concave-Frontier Oscillation Loss).** *The population frontier $Q^*(b)$ is concave and non-decreasing on $[c_{\min}, \infty)$. On a stationary i.i.d. stream ($x_t \perp \lambda_t$), any online dual policy with random $\lambda_t$, conditional spend $B_t := \mathbb{E}[c_{m(\lambda_t)}(x) \mid \lambda_t]$, and mean spend $\bar{b} := \mathbb{E}[B_t] \le b$ obeys $\mathbb{E}[Q(\lambda_t)] \le \mathbb{E}[Q^*(B_t)] \le Q^*(\bar{b}) \le Q^*(b)$, with gap at least $\frac{\mu_Q}{2}\mathrm{Var}(B_t)$ under $\mu_Q$-strong concavity.*

This concavity penalty motivates conservative dual step sizes ($\eta \le 0.02$), which we verify empirically in Study 3.

### 3.4 Discounted Ridge Stability and Ex-Ante Hard-Cap Impossibility

*Intuition for Proposition 4.* Online linear calibrators must adapt to recent shifts without blowing up on prompt cues that stay silent for thousands of queries (such as CJK or code markers during English prose traffic). Standard forgetting-factor RLS updates an inverse covariance matrix $P_t$ via Sherman–Morrison subtraction, dividing silent directions by $\gamma < 1$ on every step. That silent variance grows exponentially as $\gamma^{-t}$ (*covariance wind-up*) until the matrix condition number $\mathrm{cond}_2(P_t)$ exceeds double-precision float64 accuracy ($\sim 4.5 \times 10^{15}$), causing floating-point subtraction to produce negative eigenvalues and catastrophic weight blow-up. Maintaining the forward Gram matrix $A_t$ with a fixed, undecayed ridge floor $+\mu I$—a well-established technique from discounted linear bandits [36] and regularized adaptive control [37, 53, 38]—prevents wind-up unconditionally.

**Proposition 4 (Discounted Ridge Spectral Stability vs. RLS Wind-Up [36, 37, 53, 38]).** *Fix dimension $d \ge 1$, forgetting factor $\gamma \in (0,1)$, undecayed ridge anchor $\mu > 0$, residual bound $B_z > 0$, and feature radius $R > 0$. Initialize $A_0 = 0_{d\times d}$, $g_0 = 0_d$, and update $A_t = \gamma A_{t-1} + \psi_t\psi_t^\top$, $g_t = \gamma g_{t-1} + z_t\psi_t$, $w_t = (A_t + \mu I_d)^{-1} g_t$ with $\|\psi_t\|_2 \le R$.*
1. *For every $t \ge 1$, $A_t + \mu I_d$ is unconditionally symmetric positive definite (SPD) with $\lambda_{\min}(A_t + \mu I_d) \ge \mu > 0$ and $\mathrm{cond}_2(A_t + \mu I_d) < 1 + \frac{R^2}{\mu(1-\gamma)}$.*
2. *Whenever $|z_t| \le B_z$ for all $t \ge 1$—which holds identically for standalone `BiCaR-Shared`, `BiCaR-PerModel`, and cross-residual-clipped `BiCaR-Hier`—every iterate satisfies $\|g_t\|_2 < \frac{B_z R}{1-\gamma}$ and $\|w_t\|_2 < \frac{B_z R}{\mu(1-\gamma)}$.*
3. *(Corollary 4.1 — RLS Wind-Up)* *Textbook forgetting-factor RLS initialized at $P_0 \succ 0$ obeys $P_t^{-1} = \gamma^t P_0^{-1} + A_t$. Along any unexcited direction $v \perp \mathrm{span}\{\psi_1,\dots,\psi_t\}$, $v^\top P_t v \ge \lambda_{\min}(P_0)\|v\|_2^2 \gamma^{-t} \to +\infty$, eventually breaking float64 SPD.*

*Intuition for Proposition 5.* Finally, think of calling a reasoning LLM like riding in a taxi whose meter only prints the fare after the ride ends. Even if the router checks its estimated remaining balance before dispatching a query, a single unpredicted chain-of-thought loop can arrive with an invoice larger than the entire leftover budget. No pre-call filter can stop an overrun after the call has already executed.

**Proposition 5 (Ex-Ante Hard-Cap Impossibility).** *Consider any sequential router choosing $m_t \in \mathcal{M}$ measurably with respect to $\sigma(\mathcal{F}_{t-1}, x_t)$ where realized cost $c_{t, m_t}$ is revealed ex-post. Whenever a selectable model satisfies $\mathbb{P}(c_{t, m_t} > B - C_{\mathrm{cum}, t-1} \mid \mathcal{F}_{t-1}, x_t) > 0$, no ex-ante affordability mask based on $\hat{c}_{t,m}$ can guarantee $C_{\mathrm{cum}, T} \le B$ almost surely. Ex-ante masks therefore operate strictly as soft reserve guards; strict spending caps require provider-side `max_tokens` limits or prepaid account hard stops.*

*Exact Monte Carlo Verification.* On a 40,000-query synthetic verification benchmark (`seed=42`, full table in Appendix A), Observation 1 yields $\Delta Q_{\mathrm{KKT}}^{\mathrm{unif}} = 0.000000$ ($\tilde{\lambda}/\lambda^* = 3.000000$), Theorem 1 yields $\Delta Q_{\mathrm{KKT}} = +2.07\,\text{pp}$ even with true quality labels, Proposition 2 yields $-4.67\,\text{pp}$ ID starvation and $+6.15\,\text{pp}$ recovery, and Proposition 4 holds with $\max\|w_t\|_2 = 0.439 \ll 30.62$ while unregularized RLS reaches $\lambda_{\max}(P_{1000}) = 5{,}790.89$ (matching $0.25 \cdot 0.99^{-1000}$ to 15 significant digits).

---

## 4. Online Receipt-Only Billing Calibration Family

*Intuition for Log-Cost Calibration.* Because billing errors act multiplicatively—a $5\times$ tariff hike or a $4\times$ output-length jump multiplies dollar cost—modeling the natural logarithm $\delta_m(x) = \ln(c_m(x)/\hat{c}_m(x))$ turns multiplicative shifts into additive linear regression. Once an estimator predicts the log-shift $\hat{\delta}_{t,m}$ (measured in *nats*, where $+0.21$ nats equals a $e^{0.21} - 1 \approx +23\%$ cost increase), multiplying the offline estimate yields a strictly positive calibrated cost $\hat{c}_{t,m}^{\mathrm{eff}} = \hat{c}_m(x_t)\exp(\hat{\delta}_{t,m})$.

We evaluate three lightweight, label-free calibrators that plug identically into three standard budget pacers—Primal–Dual (`PD-Base`), Exponential Moving Average (`EMA-Pacer` [19]), and Pathwise (`Pathwise-Pacer` [21]). Given the realized invoice $c_t$ of chosen model $m_t$, every calibrator observes only the clipped log-billing residual

$$z_t := \mathrm{clip}\!\left(\ln\frac{\max(c_t, 10^{-8})}{\max(\hat{c}_{m_t}(x_t), 10^{-8})},\; -B_z,\; B_z\right), \qquad B_z = 3.0. \tag{4}$$

1. **Per-Model Exponentially Weighted Moving Average (`EWMA-PM`):** Maintains just two scalars $(n_m, s_m)$ per model, updated *only when model $m$ is called*, with forgetting factor $\gamma_{\mathrm{pm}} = 0.95$ (event-time half-life $h_{1/2} = \ln 2 / |\ln 0.95| = 13.5$ visits) and shrinkage $\mu_{\mathrm{pm}} = 2.0$:
   $$n_{m_t} \leftarrow \gamma_{\mathrm{pm}} n_{m_t} + 1, \qquad s_{m_t} \leftarrow \gamma_{\mathrm{pm}} s_{m_t} + z_t, \qquad \hat{\delta}_{t,m}^{\mathrm{EWMA}} = \mathrm{clip}\!\left(\frac{s_m}{n_m + \mu_{\mathrm{pm}}},\; c_{\mathrm{lo}},\; c_{\mathrm{hi}}\right). \tag{5}$$
2. **Shared Contextual Discounted Ridge (`BiCaR-Shared`):** Pools receipts from *all* models to fit a single $d_{\mathrm{sh}} = 19$-dimensional discounted ridge vector $w_{\mathrm{sh}}$ over an intercept plus 18 standardized, $[-5, 5]$-clipped ex-ante prompt features (10 fast surface cues such as character length, line breaks, code/math symbols, and non-ASCII ratio, plus top-8 Term Frequency–Inverse Document Frequency [TF-IDF] Singular Value Decomposition [SVD] components fit strictly on training data), using $\gamma_{\mathrm{sh}} = 0.992$ and $\mu_{\mathrm{sh}} = 30.0$:
   $$A_{\mathrm{sh}} \leftarrow \gamma_{\mathrm{sh}} A_{\mathrm{sh}} + \psi_t\psi_t^\top, \qquad g_{\mathrm{sh}} \leftarrow \gamma_{\mathrm{sh}} g_{\mathrm{sh}} + z_t\psi_t, \qquad w_{\mathrm{sh}} = (A_{\mathrm{sh}} + \mu_{\mathrm{sh}} I_{19})^{-1} g_{\mathrm{sh}}, \qquad \hat{\delta}_{t,m}^{\mathrm{Sh}} = \mathrm{clip}(\psi_t^\top w_{\mathrm{sh}}, c_{\mathrm{lo}}, c_{\mathrm{hi}}). \tag{6}$$
3. **Hierarchical Shared + Per-Model Discounted Ridge (`BiCaR-Hier`):** Combines the shared contextual vector $w_{\mathrm{sh}} \in \mathbb{R}^{19}$ with a compact $d_m = 2$-dimensional per-model vector $w_m$ over $\psi_{m,t} = [1, \phi_{\mathrm{non\_ascii}}(x_t)]^\top$ (an intercept plus standardized non-ASCII ratio capturing CJK tokenizer drift), updated via alternating Gauss–Seidel residual splitting ($\gamma_m = 0.985, \mu_m = 15.0$, Algorithm 1):
   $$\hat{\delta}_{t,m}^{\mathrm{Hier}} = \mathrm{clip}\!\big(\psi_t^\top w_{\mathrm{sh}} + \psi_{m,t}^\top w_m,\; c_{\mathrm{lo}},\; c_{\mathrm{hi}}\big), \qquad \hat{c}_{t,m}^{\mathrm{eff}} = \hat{c}_m(x_t)\exp\!\big(\hat{\delta}_{t,m}^{\mathrm{Hier}}\big). \tag{7}$$

In `BiCaR-Hier`, both Gauss–Seidel cross-residuals are clipped to $[-B_z, B_z]$ by default so Proposition 4's norm envelope holds unconditionally. Across 3,255 paired runs, this 1-line clip changes empirical accuracy by less than $0.01\,\text{pp}$ ($90\%\text{–}100\%$ exact ties), acting purely as a mathematical soundness safeguard.

```text
Algorithm 1: BiCaR-Hier (Drop-In Online Label-Free Billing Calibration)
─────────────────────────────────────────────────────────────────────────────────────────
Input: Horizon T, M models, per-query budget b > 0 (B = T*b), fallback m_0 with prior cost c_fb,
       initial shadow price lambda_0, frozen ex-ante (q_hat, c_hat), standardized cues phi(x_t) in [-5,5]^18,
       drop-in pacer in {PD-Base, EMA-Pacer, Pathwise-Pacer} with step size eta.
Defaults: d_sh=19, d_m=2, gamma_sh=0.992, mu_sh=30.0, K_res=5, gamma_m=0.985, mu_m=15.0,
          B_z=3.0, [c_lo, c_hi]=[-2.2, 2.5], b_s=max(b, 1e-6), lambda_max=100/b_s.
Init: A_sh <- 0_{19x19}, g_sh <- 0_{19}, w_sh <- 0_{19}; for each m: A_m <- 0_{2x2}, g_m <- 0_2, w_m <- 0_2;
      lambda <- clip(lambda_0, 0, lambda_max), e_ema <- 0, C_cum <- 0.

For t = 0, ..., T - 1:
  1. n_rem <- T - t;  B_rem <- B - C_cum;  psi_t <- [1, phi(x_t)^T]^T;  psi_m,t <- [1, phi_non_ascii(x_t)]^T.
  2. If B_rem <= (n_rem - 1)*c_fb + 0.5*c_fb:
       m_t <- m_0                                    // Soft ex-ante reserve guard fallback
     Else:
       delta_m <- clip(psi_t^T w_sh + psi_m,t^T w_m, c_lo, c_hi);  c_eff_m <- c_hat_m(x_t) * exp(delta_m).
       lambda_eff <- clip(lambda * (b / max(B_rem / n_rem, 1e-8))^1.5, 0, lambda_max) if Pathwise else lambda.
       s_m <- q_hat_m(x_t) - lambda_eff * c_eff_m;  mask models with c_eff_m > 1.15 * max(B_rem - (n_rem-1)*c_fb, c_fb).
       m_t <- argmax_{m in {1..M}} s_m.
  3. Invoke model m_t; observe ONLY realized invoice c_t = c_{t, m_t} (quality label y_t is NEVER observed).
     C_cum <- C_cum + c_t.
  4. z_t <- clip(ln(max(c_t, 1e-8) / max(c_hat_{m_t}(x_t), 1e-8)), -B_z, B_z).
  5. z_sh <- clip(z_t - psi_m,t^T w_{m_t}, -B_z, B_z).
     A_sh <- gamma_sh * A_sh + psi_t psi_t^T;  g_sh <- gamma_sh * g_sh + z_sh * psi_t.
     If (t + 1) mod K_res == 0 or t < 20: solve (A_sh + mu_sh I_19) w_sh = g_sh.
  6. z_mod <- clip(z_t - psi_t^T w_sh, -B_z, B_z).
     A_{m_t} <- gamma_m * A_{m_t} + psi_m,t psi_m,t^T;  g_{m_t} <- gamma_m * g_{m_t} + z_mod * psi_m,t.
     Solve (A_{m_t} + mu_m I_2) w_{m_t} = g_{m_t}.
  7. Update lambda via drop-in pacer: PD (Delta lambda = (eta/b_s)*((c_t - b)/b_s)), EMA (beta=0.10), or Pathwise.
─────────────────────────────────────────────────────────────────────────────────────────
```

*Compute, Memory, and Exact Reduction.* Algorithm 1 executes under $2{,}000$ floating-point operations per query ($O(d_{\mathrm{sh}}^2 + M d_m + d_{\mathrm{sh}}^3/K_{\mathrm{res}} + d_m^3)$) and holds just 417 `float64` scalars ($\approx 3.3\,\text{KB}$ RAM at $M = 14$), independent of horizon $T$. Disabling calibration ($\hat{\delta}_{t,m} \equiv 0$) reproduces the underlying base pacer bit-identically ($\max|\Delta| \le 2.22 \times 10^{-16}$), cleanly isolating the causal effect of online cost calibration.

---

## 5. Experimental Design, Benchmarks, and Statistical Protocol

### Benchmarks and Anti-Leakage Verification

We evaluate across four public, SHA-256-verified benchmarks totaling 25,385 routing streams (24,025 multi-split and prospective streams plus 1,360 post-pilot LODO/control streams; zero missing values):

- **SPROUT-o3mini [5]:** 43,012 deduplicated prompts across 14 LLMs ($119.0\times$ cost span) and 6 domains, with per-model input/output token counts matching official tariffs identically.
- **RouterBench (0-shot and 5-shot) [1]:** 36,481 clean 0-shot and 36,469 clean 5-shot prompts across 11 LLMs ($72.0\times$ span), including 26,802 deduplicated aligned pairs whose 0-to-5-shot cost ratio is $4.87\times\text{–}4.94\times$ ($1.43\%$ inter-model dispersion).
- **FusionBench (Strictly Blind External Validation) [35]:** 6,286 complete prompts across 20 open-weight LLMs (16 with complete pricing/token logs) and 14 domains, evaluated strictly under frozen defaults locked before running any FusionBench experiment. Exact hash and 200-character prefix checks verify **0/6,286** prompt overlap with SPROUT or RouterBench; 7 of 14 total domains and 5 of 8 LODO folds (`trivia_qa`, `squad`, `openbook_qa`, `commonsense_qa`, `boolq`, plus zero-overlap `math`, `gpqa`, `mbpp`) are strictly unseen by name.
- **AutoBench-2026-10 (CC-BY-4.0):** 201 joined raw-text prompts across 20 frontier October-2026 LLMs ($352.5\times$ cost span), used as a small-$N$ heavy-tailed reasoning stress test.

Every fold verifies zero prompt-hash intersection across training (60%), validation (20%, used strictly to initialize $\lambda_0$), ID test (20%), and held-out OOD test splits. All featurizers, predictors (linear Ridge, Histogram-based Gradient-Boosted Regression [`HistGBR`], and Multilayer Perceptron [`MLP`]), and Duan smearing bias corrections—which adjust exponentiated log-cost predictions for retransformation bias—are fit strictly on training prompts.

### Four Semantically Structured Studies and Baselines

To prevent ambiguity across experiments, we organize all 25,385 streams into four studies:

1. **Study 1 — Cross-Domain Shift (LODO):** Multi-split LODO across 10 SPROUT+RouterBench domains, zero-overlap internal holdouts (including 7 unseen-split domains), and strictly blind external FusionBench (8 domains), comparing interleaved mixed streams against contiguous OOD bursts under Ridge and HistGBR backbones.
2. **Study 2 — Provider Tariff Drift & Mid-Stream Price Shocks:** Unannounced $3\times$/$5\times$ hikes, $1\times\text{In}/5\times\text{Out}$ asymmetric hikes, $0.3\times$ cuts, gradual drift, and simultaneous multi-provider revisions across SPROUT token tables, SPROUT+RouterBench multi-split bill drift ($n=5$ unique target models), and blind external FusionBench shocks ($n=4$ unique target models).
3. **Study 3 — Uniform-Shift Controls, Ablations & Long-Horizon Stability:** Pure-ID safety controls ($\pi_{\mathrm{OOD}}=0$), RouterBench $0\to 5$-shot uniform controls (Observation 1), negative ablation baselines (`OOD-Prior-Shrink` [31], `Hull-Pruned-PD`, `Naive-Greedy-Label-PD`), step-size $\eta$ sweeps (Proposition 3), matched-spend Pareto frontiers, single-threaded CPU microbenchmarks, and full-rank $T=5{,}000\text{–}6{,}000$ `Unbounded-RLS` stress tests (Proposition 4).
4. **Study 4 — Frontier Reasoning Stress Test & Budget Tail Overruns:** Contextual AutoBench-2026-10 evaluated under strict disjoint 50/15/35 train/val/test splits alongside worst-case $\mathrm{Spend}/B$ tail quantiles across all studies (Proposition 5).

Alongside static and oracle bounds (`Cheapest`, `Strongest`, `Static-λ`, `Oracle-Cost PD`, `Offline-LP Oracle`) and three scalar pacers (`PD-Base`, `EMA-Pacer`, `Pathwise-Pacer`), we benchmark `EWMA-PM`, `BiCaR-Shared`, `BiCaR-Hier`, cumulative `RunningAvg-PM`, and two token-receipt trackers (`Receipt-Scalar` and 2-parameter `Receipt-IO`).

### Clustered Inference and Multiplicity Control

Streams sampled from the same held-out domain or target shock model share underlying prompts and shift structure, creating substantial intra-cluster correlation ($\mathrm{ICC}_1 = 0.146\text{–}0.239$, design effect $\mathrm{DEFF} = 5.0\text{–}15.6$ in Study 1; $\mathrm{DEFF} = 4.0\text{–}5.0$ in Study 2). Treating individual streams as independent would severely overstate statistical precision. We therefore average within each independent cluster first ($n = 10$ SPROUT+RouterBench domains, $n = 8$ blind FusionBench domains, $n = 5$ and $n = 4$ unique shock models), compute exact two-sided Wilcoxon signed-rank [34] and sign-flip permutation $p$-values with 10,000-draw cluster bootstrap 95% confidence intervals (CIs), and apply Holm–Bonferroni step-down adjustment within disjoint hypothesis families.

---

## 6. Empirical Results, Root-Cause Mechanics, and Regime Boundaries

### 6.1 Static Collapse, Uniform-Shift Invariance, and Falsified Baselines (Study 3)

Table 3 confirms our foundational hypotheses on static collapse and uniform scaling. Under cross-domain LODO shifts, `Static-λ` exhausts its budget early and falls back to the cheapest model on $27.2\%$ of SPROUT queries and $31.0\%$ of RouterBench queries ($77.0\%$ on MBPP), trailing adaptive `PD-Base` by $-4.28\,\text{pp}$ on SPROUT and $-9.52\,\text{pp}$ on RouterBench ($10/10$ domains, exact clustered Wilcoxon $p = 0.0020$). Yet adaptive `PD-Base` still leaves a clear structural gap below `Oracle-Cost PD` ($+1.40\,\text{pp}$ on SPROUT, $+0.45\,\text{pp}$ on RouterBench, $10/10$ domains, $p = 0.0020$). Figure 2 illustrates why: on interleaved MBPP traffic, unpriced $6\times$ code bills drive `PD-Base`'s $\lambda_t$ upward and starve ID queries (Proposition 2), whereas billing calibration stabilizes $\lambda_t$ and tracks `Oracle-Cost PD`.

On the uniform $4.87\times\text{–}4.94\times$ RouterBench $0\to 5$-shot control (Observation 1), `Static-λ` collapses into $34.1\%\text{–}40.6\%$ fallback, while `PD-Base` ($0.8302$), `BiCaR-Hier` ($0.8305$), and `Oracle-Cost PD` ($0.8303$) coincide closely when the 5-shot wrapper is visible (and within $-0.28\,\text{pp}$ when hidden). On Pure-ID controls ($\pi_{\mathrm{OOD}} = 0$), calibration remains safety-neutral ($+0.04$ to $+0.07\,\text{pp}$).

Three intuitively appealing baselines fail decisively: `OOD-Prior-Shrink` (shrinking OOD quality predictions toward flat priors via $k$-NN distance [31]) loses up to $-12.09\,\text{pp}$ on Chinese-Eval by erasing intact cross-domain quality rankings; `Hull-Pruned-PD` (pruning models below the global average convex hull) loses up to $-13.55\,\text{pp}$ by discarding query-specific specialists; and `Naive-Greedy-Label-PD` (updating quality bias greedily from observed labels without exploration) scores *below* label-free `PD-Base` on both benchmarks ($-3.24\,\text{pp}$ on Chinese-Eval) due to self-reinforcing arm lockout.

| Evaluation Regime & Method | Quality | ID Quality | $\mathrm{Spend}/B$ | Fallback % | Key Diagnostic |
|---|---:|---:|---:|---:|---|
| **SPROUT LODO (450 streams, 14 LLMs)** | | | | | |
| `Static-λ` | 0.7532 | 0.7956 | 0.978 | 27.2% | Early budget collapse |
| `PD-Base` (uncalibrated scalar pacer) | 0.7960 | 0.8568 | 0.992 | 0.1% | Leaves $+1.40\,\text{pp}$ oracle gap |
| `BiCaR-Shared + PD` | **0.7982** | **0.8585** | 0.993 | 0.1% | Leads pooled linear LODO |
| `BiCaR-Hier + PD` | 0.7977 | 0.8578 | 0.995 | 0.1% | Slight variance drag vs. Shared |
| `Naive-Greedy-Label-PD` (negative control) | 0.7953 | 0.8442 | 0.982 | 0.1% | Trails label-free `PD-Base` |
| `Oracle-Cost PD` / `Offline-LP Oracle` | 0.8100 / 0.9827 | 0.8665 / — | 0.990 / 1.000 | 0.0% | Cost-oracle / clairvoyant bounds |
| **RouterBench LODO (450 streams, 11 LLMs)** | | | | | |
| `Static-λ` | 0.5729 | 0.6001 | 0.957 | 31.0% | $77.0\%$ fallback on MBPP |
| `PD-Base` | 0.6681 | 0.7390 | 0.988 | 0.1% | Leaves $+0.45\,\text{pp}$ oracle gap |
| `BiCaR-Shared + PD` | **0.6697** | **0.7421** | 0.989 | 0.1% | Recovers ID starvation |
| `BiCaR-Hier + PD` | 0.6691 | **0.7421** | 0.989 | 0.0% | Matches Shared on ID slice |
| `Oracle-Cost PD` / `Offline-LP Oracle` | 0.6726 / 0.8793 | 0.7457 / — | 0.987 / 0.822 | 0.0% | Non-binding LP at $b_{\mathrm{frac}}=0.35$ |
| **Observation 1 Controls (180 streams)** | | | | | |
| Pure-ID SPROUT (`PD-Base` vs. `BiCaR-Hier`) | 0.8666 / 0.8674 | — | 0.99 / 0.99 | 0.1% | $+0.07\,\text{pp}$ safety-neutral |
| Pure-ID RouterBench (`PD-Base` vs. `BiCaR-Hier`) | 0.7598 / 0.7602 | — | 0.99 / 0.99 | 0.1% | $+0.04\,\text{pp}$ safety-neutral |
| Uniform $0\to 5$-shot Visible (`Static` / `PD` / `BiCaR` / `Oracle`) | 0.6929 / 0.8302 / 0.8305 / 0.8303 | — | 0.96–0.99 | 34.1% (Static) | Confirms Observation 1 ($-65.3\%$ MAE) |

*Table 3: Static collapse, adaptive scalar deficit, Observation 1 uniform-shift invariance, and negative-control summary across SPROUT and RouterBench.*

![Figure 2: Online trajectories illustrating heterogeneous blindness and recovery. (a–b) On interleaved RouterBench MBPP prompts, PD-Base inflates its shadow price to absorb 6x underpriced code bills, starving ID queries, while billing calibration tracks Oracle-Cost PD. (c–d) Under a mid-stream 5x gpt-4o-mini price hike, PD-Base keeps routing over 40% of calls to the shocked model, whereas receipt calibration diverts traffic label-free.](../results/figures/fig2_online_trajectories.png)

### 6.2 Cross-Domain Shift and Blind External Validation (Study 1)

Table 4 consolidates our clustered Holm–Bonferroni inference across blind external FusionBench, multi-split SPROUT+RouterBench, and zero-overlap internal holdouts, visualized in Figure 3. Three clear findings emerge:

1. **Universal Log-Cost Calibration Accuracy:** Contextual calibration cuts post-warmup log-cost MAE with family-wise Holm significance against raw `PD-Base` across all four domain families: SPROUT+RouterBench Ridge ($-0.161$, $10/10$, $p_{\mathrm{Holm}} = 0.0156$), SPROUT+RouterBench HistGBR ($-0.081$, $9/10$, $p_{\mathrm{Holm}} = 0.0234$), blind FusionBench Ridge ($-0.088$, $8/8$, $p_{\mathrm{Holm}} = 0.0312$), and blind FusionBench HistGBR ($-0.037$, $7/8$, $p_{\mathrm{Holm}} = 0.0469$). Across the 10 SPROUT+RouterBench interleaved LODO domains, log-cost MAE reduction correlates tightly with routing accuracy gain (Pearson $r = 0.893$, Spearman $r_S = 0.952$; dropping to $r_S = 0.358$ when contiguous bursts are pooled, validating Theorem 1's mixing boundary).
2. **Holm-Significant Blind External Gains Under Fast Linear Backbones:** On strictly blind FusionBench with a linear Ridge backbone ($n = 8$ domains), both `EWMA-PM` ($+0.371\,\text{pp}$, $8/8$, $p_{\mathrm{Holm}} = 0.0469$) and `BiCaR-Shared` ($+0.299\,\text{pp}$ mixed and $+0.223\,\text{pp}$ pooled, both $8/8$, $p_{\mathrm{Holm}} = 0.0469$) achieve family-wise significant accuracy gains. Both survive leave-one- and leave-two-domains-out sensitivity ($p \le 0.0312$), with `BiCaR-Shared` showing the most evenly distributed gains across domains (`mbpp` contributes only $25\%$ of its mean). On zero-overlap SPROUT+RouterBench holdouts, `BiCaR-Shared` leads clearly ($+0.323\,\text{pp}$, $8/10$, uncorrected $p = 0.0137$; $+0.414\,\text{pp}$ across the 7 unseen-split domains, $6/7$, $p = 0.0469$), whereas `EWMA-PM` sits near zero ($+0.039$ and $-0.045\,\text{pp}$).
3. **Complete Attenuation Under High-Capacity Nonlinear Trees:** Upgrading to nonlinear `HistGBR` on blind FusionBench collapses every calibrator—and even `Oracle-Cost PD` ($+0.195\,\text{pp}$, $p = 0.25$)—to statistical null ($p_{\mathrm{Holm}} = 1.0000$). Even on SPROUT+RouterBench HistGBR, leave-one-domain-out sensitivity shows $80\%$ of contextual gains come from a single domain (`Chinese-Eval`); removing it drops `BiCaR-Shared` to $+0.057\,\text{pp}$ and flips `BiCaR-Hier` negative ($-0.048\,\text{pp}$). Similarly, on a RouterBench MBPP burst-length sweep ($\eta = 0.02, 1/\eta = 50$), accuracy gains cross zero right at the theoretical mixing boundary $L = 1/\eta = 50$ ($+1.56\,\text{pp}$ at $L = 1 \to +0.25$ at $L = 10 \to -0.31$ at $L = 50 \to -0.78\,\text{pp}$ at $L = 600$).

| Hypothesis Family & Evaluation Slice | Cluster Unit ($p_{\min}$) | Mean $\Delta$ | Wins | Exact Wilc. $p$ | Family $p_{\mathrm{Holm}}$ | Cluster 95% CI |
|---|---|---:|:---:|---:|---:|---|
| **Blind External FusionBench LODO (Mixed)** | | | | | | |
| Ridge: `EWMA-PM` vs. `PD-Base` | $n=8$ domains (0.0078) | **+0.371 pp** | 8/8 | 0.0078 | **0.0469** | [+0.146, +0.728] |
| Ridge: `BiCaR-Shared` vs. `PD-Base` | $n=8$ domains (0.0078) | **+0.299 pp** | 8/8 | 0.0078 | **0.0469** | [+0.180, +0.437] |
| Ridge: `BiCaR-Hier` vs. `PD-Base` | $n=8$ domains (0.0078) | +0.276 pp | 7/8 | 0.0156 | 0.0625 | [+0.125, +0.464] |
| HistGBR: `EWMA-PM` / `Shared` / `Hier` vs. `PD-Base` | $n=8$ domains (0.0078) | +0.098 / -0.027 / +0.058 | 3–4/8 | $\ge 0.578$ | 1.0000 | Spans zero |
| **Blind External FusionBench LODO (Pooled)** | | | | | | |
| Ridge: `BiCaR-Shared` vs. `PD-Base` | $n=8$ domains (0.0078) | **+0.223 pp** | 8/8 | 0.0078 | **0.0469** | [+0.123, +0.333] |
| Ridge: `EWMA-PM` / `BiCaR-Hier` vs. `PD-Base` | $n=8$ domains (0.0078) | +0.290 / +0.328 pp | 6/8 / 7/8 | 0.250 / 0.023 | 1.000 / 0.117 | [-0.059,+0.802] / [+0.088,+0.690] |
| **Internal Holdouts & Multi-Split LODO (Ridge)** | | | | | | |
| SPROUT+RB Pooled: `BiCaR-Shared` vs. `PD-Base` | $n=10$ domains (0.0020) | +0.225 pp | 7/10 | 0.0273 | 0.1641 | [+0.081, +0.379] |
| Zero-Overlap Holdouts (All 10): `BiCaR-Shared` vs. `PD` | $n=10$ domains (0.0020) | +0.323 pp | 8/10 | 0.0137 | 0.1641 | [+0.120, +0.554] |
| Unseen-Split Holdouts (7): `BiCaR-Shared` vs. `PD` | $n=7$ domains (0.0156) | +0.414 pp | 6/7 | 0.0469 | 0.5156 | [+0.152, +0.708] |
| **Head-to-Head Complexity (`BiCaR-Hier` minus `EWMA-PM`)** | | | | | | |
| Blind FusionBench Ridge Mixed | $n=8$ domains (0.0078) | -0.095 pp | 2/8 | 0.4609 | 1.0000 | [-0.296, +0.066] |
| SPROUT+RB Bill Drift Shocks | $n=5$ models (0.0625) | **-0.193 pp** | **0/5** | 0.0625 | 0.3750 | [-0.248, -0.143] |
| Blind FusionBench Shocks (OLS-aligned: -0.042 pp) | $n=4$ models (0.1250) | -0.034 pp | 1/4 | 0.3750 | 1.0000 | [-0.090, +0.035] |
| Pooled Unique Shock Models *(Exploratory Meta)* | $n=9$ models (0.0039) | **-0.123 pp** | **1/9** | **0.0117** | *Exploratory* | [-0.188, -0.054] |
| **Log-Cost Calibration MAE (`BiCaR-Hier` vs. Raw `PD-Base`)** | | | | | | |
| SPROUT+RB Ridge / HistGBR | $n=10$ domains (0.0020) | **-0.161 / -0.081** | 10/10 / 9/10 | 0.0020 / 0.0039 | **0.0156 / 0.0234** | [-0.287,-0.061] / [-0.149,-0.031] |
| Blind FusionBench Ridge / HistGBR | $n=8$ domains (0.0078) | **-0.088 / -0.037** | 8/8 / 7/8 | 0.0078 / 0.0156 | **0.0312 / 0.0469** | [-0.154,-0.039] / [-0.058,-0.017] |

*Table 4: Clustered Holm–Bonferroni statistical inference across blind external validation, internal LODO/holdouts, head-to-head complexity comparisons, and log-cost MAE calibration. Non-significant HistGBR slices indicate no demonstrated gain at $n = 8$, not proof of exact zero effect.*

![Figure 3: Strictly blind external FusionBench validation (20 LLMs, zero prompt overlap). (a) Under linear Ridge, both EWMA-PM (+0.371 pp) and BiCaR-Shared (+0.299 pp) achieve 8/8 Holm-significant gains, whereas HistGBR collapses to statistical null. (b) Prospective tariff shocks across four target models.](../results/figures/fig10_fusionbench_prospective.png)

### 6.3 Provider Tariff Shocks and Why Simpler Per-Model EWMA Beats Hierarchical Calibration (Study 2)

Head-to-head accuracy comparisons consistently favor simpler `EWMA-PM` over coupled `BiCaR-Hier` under isolated provider price shifts (Table 4 and Figure 4). On SPROUT+RouterBench multi-split bill drift, `EWMA-PM` beats `BiCaR-Hier` on all **5 of 5** unique target models ($+0.781\,\text{pp}$ vs. $+0.588\,\text{pp}$ over `PD-Base`; $-0.193\,\text{pp}$ deficit for `BiCaR-Hier`, secondary $n=15$ shock-cell Wilcoxon $p = 0.0125$). On SPROUT token-table shocks, `EWMA-PM` again leads by $+0.075\,\text{pp}$. On blind external FusionBench shocks, `EWMA-PM` beats `BiCaR-Hier` on 3 of 4 models ($+0.237\,\text{pp}$ vs. $+0.202\,\text{pp}$; $-0.034\,\text{pp}$ gap, widening to $-0.042\,\text{pp}$ after train-only Ordinary Least Squares [OLS] alignment of a stale `deepseek-r1` upstream pricing column documented in Appendix B). Pooling all $n = 9$ unique shock models across both corpora confirms a consistent advantage for `EWMA-PM` (**8 of 9 models**, $-0.123\,\text{pp}$, exact Wilcoxon $p = 0.0117$; **8 of 8** excluding `deepseek-r1`, $p = 0.0078$). Because `BiCaR-Hier` fails to achieve Holm-adjusted (or even uncorrected) superiority over `EWMA-PM` on all six head-to-head complexity tests (Table 4), our pre-specified parsimony criterion rejects `BiCaR-Hier` as a default calibrator.

![Figure 4: Simple and token-receipt baselines across provider tariff drift. (a) SPROUT token-table shocks show EWMA-PM leading isolated hikes, whereas all passive zero-exploration calibrators lose to PD-Base under simultaneous multi-provider price cuts. (b) Multi-split bill drift shows EWMA-PM beating BiCaR-Hier on 5/5 models.](../results/figures/fig9_simple_baselines_price_drift.png)

#### Exact Analytical Root Cause of Hierarchical Failure

Why does `BiCaR-Hier` underperform a 2-scalar EWMA on tariff shocks despite having strictly lower log-cost MAE? First-principles analysis exposes three compounding mechanisms (Figure 5a):

1. **Slower Warm-Start Forgetting ($3.1\times\text{–}3.4\times$):** After $k$ post-shock visits to a shocked model, an uncoupled estimator's step response is $f(k; \gamma, \mu) = (1 - \gamma^k)/(1 + (1-\gamma)\mu)$. `EWMA-PM` ($\gamma_{\mathrm{pm}}=0.95, \mu_{\mathrm{pm}}=2.0$) cuts stale history in half every $13.5$ visits, whereas `BiCaR-Hier`'s per-model block ($\gamma_m=0.985, \mu_m=15.0$) has a $45.9$-visit half-life ($3.40\times$ slower) and $7.5\times$ stronger ridge shrinkage. On a $5\times$ jump ($\Delta = \ln 5 = 1.609$ nats), `EWMA-PM` separates the shocked model $3.07\times$ faster at $k = 1$ visit and $3.20\times$ faster at $k = 10$ visits ($0.587$ vs. $0.183$ nats).
2. **Permanent Alternating Gauss–Seidel Intercept Spillover:** Because both $w_{\mathrm{sh}}$ and $w_m$ include an intercept coordinate, alternating updates cannot distinguish a single-model price hike from a global prompt shift (the classic additive backfitting collinearity [40, 39]). Suppose model 1 is chosen with probability $\nu_1$ under log-price jump $\Delta$, while all other models have shift $0$. Writing the steady-state shrinkage products $\kappa_{\mathrm{sh}} = (1-\gamma_{\mathrm{sh}})\mu_{\mathrm{sh}} = 0.24$ and $\kappa_m = (1-\gamma_m)\mu_m = 0.225$, solving the coupled fixed-point system
   $$w_{\mathrm{sh}}^* = \frac{\nu_1(\Delta - w_1^*) - (1-\nu_1)w_{\mathrm{other}}^*}{1 + \kappa_{\mathrm{sh}}}, \qquad w_1^* = \frac{\Delta - w_{\mathrm{sh}}^*}{1 + \kappa_m}, \qquad w_{\mathrm{other}}^* = \frac{-w_{\mathrm{sh}}^*}{1 + \kappa_m} \tag{8}$$
   eliminates $w_1^*$ and $w_{\mathrm{other}}^*$ cleanly to yield exact permanent shared-intercept spillover:
   $$w_{\mathrm{sh}}^* = \frac{\kappa_m}{(1 + \kappa_{\mathrm{sh}})(1 + \kappa_m) - 1}\,\nu_1\Delta = \frac{0.225}{1.24 \times 1.225 - 1}\,\nu_1\Delta = \frac{75}{173}\,\nu_1\Delta \approx 0.4335\,\nu_1\Delta. \tag{9}$$
   In plain terms, during a $5\times$ hike on one model ($\nu_1 = 0.25$), after 30 visits the shared intercept absorbs $+0.212$ nats—falsely inflating the predicted cost of *every unshocked model* by $e^{0.212} - 1 \approx +23.6\%$ and slowing substitution away from the overpriced arm. Live closed-loop routing on a $5\times$ `gpt-4o-mini` shock confirms this directly: cross-model bleed jumps from $0.201$ (`EWMA-PM`, post-shock quality $0.8521$) to $0.793$ (`BiCaR-Hier`, post-shock quality $0.8473$).
3. **Wall-Clock Versus Event-Time Decay Asymmetry:** The shared matrix $A_{\mathrm{sh}}$ decays on every incoming query (*wall-clock time*), whereas each model matrix $A_m$ decays only when model $m$ is selected (*event time*). When a shocked model receives $10\%$ of traffic, $A_{\mathrm{sh}}$ forgets pre-shock history in ~86 global queries while $A_m$ requires ~459 global queries, ensuring the shared intercept reacts first and traps the shock.

*Causal Ablation Proving an Irreducible Trade-Off.* To test causality directly, we ran an exploratory retrospective ablation on SPROUT+RouterBench removing the intercept from $w_{\mathrm{sh}}$ and matching `EWMA-PM`'s per-model speed (strictly excluded from blind FusionBench and AutoBench). That decoupled design eliminates $100\%$ of `BiCaR-Hier`'s shock deficit ($+1.084\,\text{pp}$ vs. $+1.056\,\text{pp}$ `EWMA-PM` and $+0.824\,\text{pp}$ `BiCaR-Hier`), yet collapses `Chinese-Eval` LODO accuracy from $+0.511\,\text{pp}$ (`BiCaR-Shared`) to $+0.018\,\text{pp}$ because fast per-model intercepts absorb shared prompt shifts noisily. `EWMA-PM` versus `BiCaR-Shared` therefore reflects a genuine structural bias–variance trade-off rather than a hyperparameter oversight.

![Figure 5: First-principles root causes of regime specialization. (a) Warm-start 5x tariff shock showing EWMA-PM's 3.1x–3.2x faster response and BiCaR-Hier's +0.212 nat (+23.6%) Gauss–Seidel spillover onto unshocked models. (b) Two-way ANOVA log-billing residual variance shares explaining why shared contextual calibration leads on RouterBench Ridge (79.4% shared %Q) while nonlinear HistGBR on FusionBench pushes irreducible interaction %E to 62.4%.](../results/figures/fig13_root_cause_gauss_seidel_ewma.png)

### 6.4 Two-Way ANOVA Regime Map, Matched-Spend Pareto, and End-to-End Latency

To explain *when* shared contextual calibration beats per-model smoothing on cross-domain shifts, we apply 2-way ANOVA to held-out log-billing residual matrices $\delta_{i,m} = \ln(c_{i,m}/\hat{c}_{i,m})$, splitting variance into three orthogonal shares: shared prompt shift (`%Q`, captured by `BiCaR-Shared`), per-model offset (`%M`, captured by `EWMA-PM`), and residual query-by-model interaction (`%E`, largely unobservable chain-of-thought length). Table 5 and Figure 5b show an exact correspondence between variance structure and empirical winners:

- On **RouterBench Ridge**, shared prompt structure dominates ($79.4\%$ `%Q` vs. $2.1\%$ `%M`), so `BiCaR-Shared` wins decisively—beating `EWMA-PM` across 7-budget matched-spend Pareto frontiers on MBPP (`BiCaR-Hier` $+1.936\,\text{pp}$ vs. `EWMA-PM` $+0.079\,\text{pp}$, a $+1.86\,\text{pp}$ Pareto gap; Figure 6a).
- On **FusionBench HistGBR**, nonlinear trees already cut total residual variance below half of RouterBench/SPROUT Ridge ($0.177$ vs. $0.391\text{–}0.419$) and leave $62.4\%$ irreducible interaction variance `%E`, collapsing all calibrators to null. On `FusionBench:mbpp (HistGBR)`, models shift in opposite directions ($0.46\times$ to $1.06\times$); averaging across models hurts `BiCaR-Shared` ($-0.177\,\text{pp}$) while per-model tracking helps `EWMA-PM` ($+1.330\,\text{pp}$, though dropping `mbpp` flips `EWMA-PM` to $-0.078\,\text{pp}$).

Crucially, Table 5 reveals a decisive systems trade-off when comparing fast linear backbones against nonlinear trees (Figure 6b). While online calibrator updates take only $0.045\text{–}0.102\,\text{ms/query}$ on a single Apple M1 CPU thread, **end-to-end single-query routing latency** (featurizer + quality/cost predictors + online calibrator) is **$1.68\text{–}1.73\,\text{ms/query}$** for `Ridge` + calibrator versus **$19.84\,\text{ms/query}$** for `HistGBR`—an **$11.5\times$ to $11.8\times$ end-to-end speedup**. Paired spend-quality audits also rule out spend confounding across every main suite: Spearman $r_S(\Delta Q, \Delta \mathrm{Spend}/B)$ is $+0.048$ to $+0.059$ (not significant) on SPROUT+RouterBench LODO, $-0.011$ to $-0.015$ (not significant) on blind FusionBench, and $-0.215$ ($p = 0.0012$, anti-confounded) on multi-split bill drift.

| Part A: 2-Way ANOVA Residual Variance | Total Var. | Shared `%Q` | Model `%M` | Inter. `%E` | Empirical Accuracy Winner |
|---|---:|---:|---:|---:|---|
| RouterBench (`Ridge`) | 0.3905 | **79.4%** | 2.1% | 18.5% | `BiCaR-Shared` (Holdouts $+0.41\,\text{pp}$; MBPP Pareto $+1.86\,\text{pp}$) |
| SPROUT (`Ridge`) | 0.4194 | 47.2% | 6.8% | 46.0% | `BiCaR-Shared` (prompt shift) / `EWMA-PM` (tariff drift) |
| FusionBench (`Ridge`) | 0.1877 | 39.6% | 4.6% | 55.8% | Both Holm-sig. (`EWMA-PM` $+0.37\,\text{pp}$; `Shared` $+0.30\,\text{pp}$) |
| FusionBench (`HistGBR`) | **0.1770** | **33.3%** | 4.3% | **62.4%** | Statistical null for all calibrators & `Oracle-Cost PD` |
| **Part B: Apple M1 Single-Thread CPU Time** | **Step (ms/q)** | **Featurizer** | **Backbone** | **End-to-End** | **Relative Speed vs. `HistGBR`** |
| `PD-Base` (`Ridge`) | 0.022 | 1.539 | 0.093 | 1.653 ms/q | $12.0\times$ faster |
| `EWMA-PM` (`Ridge`) | **0.045** | 1.539 | 0.093 | **1.676 ms/q** | **$11.8\times$ faster** |
| `BiCaR-Shared` (`Ridge`) | **0.063** | 1.539 | 0.093 | **1.694 ms/q** | **$11.7\times$ faster** |
| `BiCaR-Hier` (`Ridge`, clipped / unclipped) | 0.102 / 0.075 | 1.539 | 0.093 | 1.733 ms/q | $11.5\times$ faster |
| `BiCaR-Hier` (`HistGBR`) | 0.102 | 1.539 | 18.197 | **19.837 ms/q** | $1.0\times$ baseline |

*Table 5: Two-way ANOVA residual variance structure across benchmarks and reconciled single-threaded Apple M1 CPU latency breakdown (Part B measures the clean online inner loop; adding diagnostic research telemetry wraps `BiCaR-Hier` to $0.171\,\text{ms/q}$).*

![Figure 6: Matched-realized-spend Pareto frontier and single-threaded CPU latency. (a) Seven-budget Pareto curve on SPROUT 5x gpt-4o-mini confirming spend-free accuracy gains. (b) End-to-end single-query CPU latency showing linear Ridge plus lightweight calibration runs 11.5x–11.8x faster than HistGBR.](../results/figures/fig12_pareto_and_latency.png)

### 6.5 Long-Horizon Stability and Four Explicit Negative Boundaries (Studies 3 & 4)

*Full-Rank Long-Horizon RLS Collapse (Proposition 4).* Over short streams ($T = 1{,}500$), `Unbounded-RLS` masks instability behind output clipping while inflating weight norms $4.7\times\text{–}20.5\times$ ($\|w_{\mathrm{sh}}\|_2$ up to $8.99$ vs. $0.44$ for `BiCaR-Hier`). Extending real RouterBench streams (English prose followed by Chinese-Eval in a full-rank 18-feature space) to multi-hour horizons ($T = 5{,}000\text{–}6{,}000$) triggers Proposition 4's exact failure: $\lambda_{\max}(P_{\mathrm{sh}})$ crosses $4.05 \times 10^{11}$–$1.25 \times 10^{15}$, Sherman–Morrison subtraction loses float64 SPD ($\lambda_{\min}(P_{\mathrm{sh}}) = -947$ at $t = 3{,}500$ and $-4.58 \times 10^5$ at $t = 4{,}500$), and `Unbounded-RLS` OOD accuracy collapses by **$-2.45\,\text{pp}$ ($T = 5{,}000$) to $-5.84\,\text{pp}$ ($T = 6{,}000$) even with clipping enabled** ($-13.78\,\text{pp}$ unclipped with up to 228 numeric overflows). Discounted ridge (`BiCaR-Hier`) stays bounded at $\|w\|_2 \le 0.47$, $\lambda_{\min} \ge 30.0$, and zero overflows (Figure 7a–b).

![Figure 7: Multi-split LODO across Ridge vs. HistGBR backbones and long-horizon RLS failure. (a) Three-split mixed LODO averages across 10 domains showing BiCaR-Shared leading under Ridge while HistGBR gains concentrate on Chinese-Eval. (b) Real RouterBench T=5,000–6,000 stress test proving Unbounded-RLS float64 SPD collapse (-2.45 to -13.78 pp) versus unconditionally bounded Discounted Ridge.](../results/figures/fig11_hgb_multisplit_and_rls_t5000.png)

Four sharp empirical conditions bound where passive receipt-only calibration cannot improve accuracy (Figure 8):

1. **High-Capacity Nonlinear Backbones (Condition $\to$ Null Gain):** When offline `HistGBR` predictors already absorb nonlinear prompt-cost curvature on blind FusionBench, neither online calibrators ($p_{\mathrm{Holm}} = 1.0000$) nor `Oracle-Cost PD` ($+0.195\,\text{pp}$, $p = 0.25$) show statistically detectable LODO accuracy gains at $n = 8$.
2. **Unannounced Price Cuts Without Exploration (Condition $\to$ Asymmetric Blindness):** Passive calibrators observe bills only for selected models. When previously expensive frontier models receive sudden tariff cuts in SPROUT's multi-provider revision scenario (Figure 4a), unchosen models are never sampled; all passive calibrators lose $-0.16$ to $-0.71\,\text{pp}$ relative to `PD-Base` while `Oracle-Cost PD` gains $+0.995\,\text{pp}$. (Meanwhile, `Receipt-IO` exhibits the lowest budget overrun tail [$1.020\times$] partly because Duan smearing inflates predicted output tokens by $1.37\times\text{–}1.89\times$.)
3. **Inverted Reasoning Cost–Quality Correlation (Study 4, AutoBench-2026-10):** Across 20 frontier October-2026 reasoning models evaluated on a strict disjoint 50/15/35 train/val/test split, **19 of 20 models exhibit negative within-model correlation between cost and correctness** (mean $r = -0.2085$, reaching $-0.3846$ on `Minimax-m3`). Unsolved problems trigger lengthy failed reasoning loops while correct solutions finish quickly. Consequently, online calibration yields zero accuracy gain (`Ridge PD-Base` $0.9335$ vs. calibrators $0.9327\text{–}0.9331$; `HistGBR PD-Base` $0.9286$ vs. $0.9260\text{–}0.9272$), mirroring our latent-CoT boundary on GPQA ($-0.27\,\text{pp}$) and MATH ($0.00\,\text{pp}$), where `o3-mini` averages 2,573 output tokens from 600-character prompts.
4. **Heavy-Tailed Single-Call Overruns (Proposition 5, Figure 8b):** Although median $\mathrm{Spend}/B$ sits tightly at $0.95\text{–}1.00$ across all 25,385 streams, worst-case single-call reasoning traces breach the soft ex-ante reserve guard: $\max \mathrm{Spend}/B$ reaches **$1.084\times$** on SPROUT token shocks (a single $\$0.137 = 9.9\%\,B$ `o3-mini` call), **$1.106\times$** on multi-split bill drift (a $\$0.167 = 12.1\%\,B$ call), **$1.686\times$** on AutoBench-2026-10 (a single $\$0.523 = 79.4\%\,B$ `Gpt-5.6-sol` trace), and **$1.023\times$** even for `Oracle-Cost PD` due to the $1.15\times$ soft reserve margin.

![Figure 8: Regime-boundary synthesis and budget tail overruns. (a) Clustered quality deltas across five defining evaluation axes confirm that EWMA-PM leads tariff drift while BiCaR-Shared leads linear contextual holdouts. (b) Worst-case Spend/B across studies verifies Proposition 5: soft ex-ante reserve guards permit up to 1.11x–1.69x tail overruns under heavy-tailed reasoning calls.](../results/figures/fig14_regime_map_and_budget_tails.png)

---

## 7. Practitioner Deployment Guide, Limitations, and Conclusion

Table 6 distills our theoretical proofs and 25,385-stream empirical findings into an actionable regime decision map and concise answers to RQ1–RQ4.

| Deployment Regime / Condition | Recommended Configuration | Verified Mechanism & Evidence | Mandatory Operational Guardrail |
|---|---|---|---|
| **Isolated API Tariff Hikes / Per-Model Drift** | **`EWMA-PM` + `PD-Base`** ($0.045\,\text{ms/q}$ step) | Beats `BiCaR-Hier` on 8/9 shock models ($p=0.012$); zero cross-model intercept spillover; $3.1\times\text{–}3.4\times$ faster tracking. | Add periodic $\varepsilon$-exploration or provider tariff webhook for price *cuts*. |
| **Shared Prompt-Structure Shift + Low-Latency SLA** | **`BiCaR-Shared` + `Ridge`** ($1.69\,\text{ms/q}$ end-to-end) | Captures shared `%Q` shift ($79\%$ RB); Holm-sig. on blind FusionBench ($8/8$, $p_{\mathrm{Holm}}=0.047$); $11.7\times$ faster than `HistGBR`. | Keep dual step size $\eta \le 0.02$ (Prop. 3) and undecayed ridge $\mu_{\mathrm{sh}} > 0$ (Prop. 4). |
| **High-Capacity Nonlinear Backbone (`HistGBR`)** | **`PD-Base` (or `EWMA-PM` for tariffs only)** | `HistGBR` ($19.8\,\text{ms/q}$) absorbs static curvature offline; LODO calibrator gains collapse to null on blind FusionBench ($p_{\mathrm{Holm}}=1.00$). | Use contextual calibration only if log-cost MAE telemetry is required. |
| **Uniform Prompt Inflation (e.g., Few-Shot Templates)** | **`PD-Base` alone** (no calibrator needed) | Scalar pacing is exact under uniform shift (Obs. 1: $0.8302$ vs. $0.8303$ oracle); never deploy `Static-λ` ($34\%\text{–}41\%$ fallback). | Ensure $\lambda_{\max}$ ceiling does not saturate above $\alpha\lambda^*$. |
| **Heavy-Tailed Long-Reasoning Pool (`o3-mini`, LRMs)** | **Provider `max_tokens` + Prepaid Hard Stop** | Ex-ante masks cannot prevent $1.08\times\text{–}1.69\times$ single-call tail breaches (Prop. 5); $19/20$ AutoBench models have $\mathrm{corr}(C,Q) < 0$. | Pair billing calibration with test-time token-budget caps [13, 22]. |

*Table 6: Practitioner regime deployment guide answering RQ1–RQ4. Never deploy `Static-λ`, `Unbounded-RLS` over multi-hour horizons, exploration-free greedy label bias updates, flat-prior OOD quality shrinkage, or global convex-hull model pruning.*

### Limitations and Threats to Validity

Five transparent limitations bound our conclusions: (1) *Latent reasoning variance and negative $\mathrm{corr}(C,Q)$:* ex-ante prompt features cannot predict stochastic internal chain-of-thought length on GPQA, MATH, or AutoBench-2026-10; (2) *Nonlinear backbone attenuation and contiguous bursts:* strong `HistGBR` predictors leave negligible LODO accuracy headroom on blind FusionBench, and contiguous domain bursts ($L \gtrsim 1/\eta$) allow scalar $\lambda_t$ to track domain blocks temporally; (3) *Asymmetric passive price-cut blindness:* zero-exploration receipt tracking detects hikes on active arms but misses price cuts on unchosen arms without exploration or tariff webhooks; (4) *Soft reserve guard tail overruns:* single heavy-tailed calls breach ex-ante budget margins by $1.08\times\text{–}1.69\times$ (Proposition 5); and (5) *Modest cluster sizes and protocol governance:* domain and model cluster sizes ($n = 4\text{–}10$) limit Holm-corrected power for subtle $0.15\text{–}0.35\,\text{pp}$ effects, the pooled $n = 9$ shock comparison and decoupled-intercept ablation are exploratory, and pre-run protocol adjustments (e.g., AutoBench $N = 203 \to 201$ raw-text join and `deepseek-r1` train-only tariff alignment, detailed in Appendix C) rely on immutable code invariance and chronological artifact records rather than an external public registry.

### Ethical Considerations and AI-Assistance Disclosure

All four datasets (SPROUT, RouterBench, FusionBench, and AutoBench-2026-10) are public, de-identified research benchmarks containing zero personally identifiable information (PII); no human subjects were recruited and no live commercial API traffic was generated. Automated AI research, coding, mathematical verification, and editorial assistants were used for software scaffolding, proof verification, independent review, and prose refinement under continuous human oversight. Every quantitative claim, statistical test, dataset checksum, and citation entry was independently verified against deterministic code execution and primary upstream literature.

### Conclusion

Label-free online multi-LLM routing under cumulative dollar budgets obeys a clean geometric and statistical structure. Scalar shadow-price pacing handles uniform cost scaling effortlessly (Observation 1), yet fails provably under heterogeneous domain or model shifts (Theorem 1), triggering cross-slice starvation, concavity-driven oscillation loss, and unavoidable single-call tail breaches under soft reserve guards (Propositions 2–5). Across 25,385 routing streams on four benchmarks under clustered Holm–Bonferroni testing, no single receipt-only calibrator dominates every regime: alternating hierarchical calibration loses to simple per-model smoothing on tariff shocks due to slower forgetting and $43.4\%$ shared-intercept spillover. Practitioners gain most by matching minimal tools to the dominant shift—per-model EWMA for API price drift, shared contextual discounted ridge with fast linear backbones ($1.69\,\text{ms/query}$) for shared prompt-structure shifts, undecayed ridge regularization to prevent long-horizon RLS collapse, and provider token caps for heavy-tailed reasoning workloads.

---

## Appendix A: Proofs and 40,000-Query Monte Carlo Verification

**Proof of Lemma 1 & Theorem 1.** By strong duality (Proposition 1), $Q^*(b) = \lambda^* b + \mathbb{E}_x[\max_k(q_k(x) - \lambda^* c_k(x))]$. Subtracting $\mathbb{E}_x[\langle \Pi(x), q(x) \rangle]$ and adding and subtracting $\lambda^*\mathbb{E}_x[\langle \Pi(x), c(x) \rangle]$ yields Equation (3), whose two terms are both nonnegative for any feasible $\Pi$. Fix any scalar $\lambda \ge 0$. If $\lambda > \tau_{\mathrm{low}}$, then for every $x \in \mathcal{S}_{\mathrm{low}}$, $(q_i - \lambda \hat{c}_i) - (q_j - \lambda \hat{c}_j) = (\hat{c}_j - \hat{c}_i)(\lambda - r_{i\to j}^{\mathrm{hat}}(x)) > 0$, forcing $m_{\mathrm{uncal}}(x;\lambda) \neq j$ and hence $\Delta_{\mathrm{Lag}}(x, m_{\mathrm{uncal}}; \lambda^*) \ge \varepsilon$. Symmetrically, if $\lambda \le \tau_{\mathrm{low}} < \tau_{\mathrm{high}}$, then $j'$ strictly dominates $i'$ on $\mathcal{S}_{\mathrm{high}}$, forcing $\Delta_{\mathrm{Lag}} \ge \varepsilon$ there. Combining both exhaustive cases gives $\mathbb{E}_x[\Delta_{\mathrm{Lag}}(x, m_{\mathrm{uncal}}(x;\lambda); \lambda^*)] \ge \varepsilon \min\{\mathbb{P}(\mathcal{S}_{\mathrm{low}}), \mathbb{P}(\mathcal{S}_{\mathrm{high}})\}$ uniformly over $\lambda \ge 0$. On an i.i.d. stream where $\lambda_t \perp x_t$, applying Equation (3) to the time-averaged randomized policy $\bar{\Pi}(x) = \int_0^\infty e_{m_{\mathrm{uncal}}(x;\lambda)}\,d\mathcal{L}(\lambda)$ and invoking Fubini's theorem establishes Part (2).

**Proof Sketch of Propositions 2, 4, and 5.** For Proposition 2, revealed preference yields monotone non-increasing $C_s(\theta)$ and $Q_s(\theta_1) - Q_s(\theta_2) \ge \theta_1(C_s(\theta_1) - C_s(\theta_2))$ for $\theta_2 > \theta_1$; because $\theta_{\mathrm{ID}}/\theta_{\mathrm{OOD}} = \rho_{\mathrm{OOD}}/\rho_{\mathrm{ID}} \neq 1$, budget clearing forces $\lambda^*$ strictly between $\theta_{\mathrm{ID}}$ and $\theta_{\mathrm{OOD}}$. For Proposition 4, unrolling $A_t = \sum_{s=1}^t \gamma^{t-s}\psi_s\psi_s^\top \succeq 0$ gives $v^\top(A_t + \mu I)v \ge \mu\|v\|_2^2$, $\|A_t\|_2 < R^2/(1-\gamma)$, and $\|g_t\|_2 < B_z R/(1-\gamma)$, whereas Sherman–Morrison induction yields $P_t^{-1} = \gamma^t P_0^{-1} + A_t$, so Cauchy–Schwarz on $v \perp \mathrm{span}\{\psi_1,\dots,\psi_t\}$ gives $v^\top P_t v \ge \lambda_{\min}(P_0)\|v\|_2^2\gamma^{-t}$. For Proposition 5, since $m_t$ is fixed before $c_{t,m_t}$ is drawn, cumulative spend exceeds $B$ immediately on the positive-probability event $\{c_{t,m_t} > B - C_{\mathrm{cum},t-1}\}$.

| Formal Result | Synthetic Test Metric (`seed=42`, $N_{\mathrm{MC}} = 40{,}000$) | Exact Observed Value | Analytical Check |
|---|---|---:|---|
| Observation 1 | Uniform KKT gap ($\alpha = 3.0$) / $\tilde{\lambda}/\lambda^*$ | `0.000000` / `3.000000` | Exact $0$ / exact $\alpha = 3$ |
| Theorem 1 | Uncalibrated vs. KKT-calibrated quality ($\rho_{\mathrm{OOD}}=[1,1.5,4]$) | `0.763260` vs. `0.783929` | $\Delta Q_{\mathrm{KKT}} = +2.067\,\text{pp} > 0$ |
| Proposition 2 | ID starvation / Calibrated ID recovery | `-4.669 pp` / `+6.149 pp` | $\lambda_{\mathrm{mix}} = 0.4277 > \lambda_{\mathrm{ID}}^* = 0.3160$ |
| Proposition 4 | Discounted ridge $\max\|w_t\|_2$ vs. upper bound | `0.4385` vs. `30.6186` | $69.8\times$ safety margin |
| Corollary 4.1 | `Unbounded-RLS` $\lambda_{\max}(P_{1000})$ ($\gamma=0.99, P_0=0.25I$) | `5790.891275897701` | Matches $0.25\cdot 0.99^{-1000}$ to 15 digits |

*Table A1: Exact Monte Carlo verification of theoretical results.*

---

## Appendix B: Forensic Data-Hygiene Sensitivity and Per-Domain Breakdown

1. **FusionBench `deepseek-r1` Upstream Tariff Verification:** Across all 6,286 FusionBench queries, `deepseek-r1`'s recorded `cost` matches official DeepSeek-R1 pricing ($\$0.55$/1M input, $\$2.19$/1M output [35], Table 8) to IEEE-754 machine precision ($8.67 \times 10^{-19}$ USD), while upstream metadata retained stale Together AI columns ($\$3.00/\$7.00$, ratio $0.302\times$). Study 1 LODO uses `cost` directly and is $100\%$ unaffected. Re-running Study 2 FusionBench shocks with leak-free train-only 2-parameter OLS tariff recovery reproduces $\$0.550000/\$2.190000$ on all three splits and widens `EWMA-PM`'s accuracy lead over `BiCaR-Hier` from $-0.034\,\text{pp}$ to $-0.042\,\text{pp}$ ($1/4$ models; `EWMA-PM` vs. `PD-Base` $9/12$ cells, $p = 0.0425$).
2. **AutoBench-2026-10 Leak-Free Split Sensitivity:** Auditing our initial Study 4 script uncovered in-sample $\lambda_0$ initialization across the 201 prompts. Re-running with a strict disjoint 50/15/35 train/val/test split reproduces identical null accuracy deltas (`Ridge`: `PD-Base` $0.9335$, `EWMA-PM` $0.9331$, `BiCaR-Hier` $0.9327$, `BiCaR-Shared` $0.9327$, `Oracle-Cost PD` $0.9315$; `HistGBR`: $0.9286$ vs. $0.9260\text{–}0.9272$) and $1.39\times\text{–}1.66\times$ tail overruns (`Oracle-Cost PD` $1.026\times\text{–}1.032\times$, $0.0\% > 5\%$).
3. **Budget Tail Overruns ($\mathrm{Spend}/B$) Across All Studies:** Median $\mathrm{Spend}/B$ lies in $[0.951, 0.999]$ across every study, while 99th-percentile / maximum $\mathrm{Spend}/B$ for `BiCaR-Hier` vs. `EWMA-PM` vs. `Oracle-Cost PD` are: Study 1 SPROUT+RB LODO ($1.013/1.038$ vs. $1.014/1.038$ vs. $1.001/1.003$), Study 1 FusionBench LODO ($1.009/1.020$ vs. $1.009/1.023$ vs. $1.003/1.005$), Study 2 SPROUT Token Shocks ($1.078/1.084$ vs. $1.063/1.082$ vs. $1.001/1.002$), Study 2 Multi-Split Bill Drift ($1.052/1.106$ vs. $1.068/1.071$ vs. $1.001/1.002$), and Study 4 AutoBench Contextual ($1.453/1.686$ vs. $1.281/1.623$ vs. $1.021/1.023$).

---

## Appendix C: Hyperparameters, Protocol Governance, and Reproducibility

Frozen defaults used across all studies: dual step $\eta = 0.02$, EMA smoothing $\beta_{\mathrm{ema}} = 0.10$, `EWMA-PM` $(\gamma_{\mathrm{pm}}=0.95, \mu_{\mathrm{pm}}=2.0)$, `BiCaR-Shared` $(\gamma_{\mathrm{sh}}=0.992, \mu_{\mathrm{sh}}=30.0, d_{\mathrm{sh}}=19)$, `BiCaR-Hier` per-model $(\gamma_m=0.985, \mu_m=15.0, d_m=2)$, `Receipt-Scalar` ($\gamma_{\mathrm{rc}}=0.60$), `Receipt-IO` ($\gamma_{\mathrm{io}}=0.70, \mu_{\mathrm{io}}=10^{-4}$), residual clip $B_z = 3.0$, output clip $[-2.2, 2.5]$, and soft reserve slack $1.15\times$. Clean-room reproduction of our verification suite confirms exact byte-for-bit numerical parity ($\max|\Delta| = 0.000 \times 10^0$) across eight SHA-256-verified dataset files and deterministic unit tests.

---

## References

[1] Q. J. Hu, J. Bieker, X. Li, N. Jiang, B. Keigwin, G. Ranganath, et al. *RouterBench: A Benchmark for Multi-LLM Routing System*. arXiv:2403.12031, 2024.  
[2] I. Ong, A. Almahairi, V. Wu, W.-L. Chiang, T. Wu, J. E. Gonzalez, et al. *RouteLLM: Learning to Route LLMs with Preference Data*. arXiv:2406.18665, 2024.  
[3] D. Ding, A. Mallick, C. Wang, R. Sim, S. Mukherjee, V. Ruhle, et al. *Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing*. arXiv:2404.14618, 2024.  
[4] J. Dekoninck, M. Baader, and M. Vechev. *A Unified Approach to Routing and Cascading for LLMs*. arXiv:2410.10347, 2024.  
[5] S. Somerstep, F. Maia Polo, A. F. Melo de Oliveira, P. Mangal, M. Silva, O. Bhardwaj, et al. *CARROT: A Cost Aware Rate Optimal Router*. arXiv:2502.03261, 2025.  
[6] P. Aggarwal, A. Madaan, A. Anand, S. P. Potharaju, S. Mishra, P. Zhou, et al. *AutoMix: Automatically Mixing Language Models*. arXiv:2310.12963, 2023.  
[7] L. Chen, M. Zaharia, and J. Zou. *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance*. arXiv:2305.05176, 2023.  
[8] Y.-N. Chuang, P. K. Sarma, P. Gopalan, J. Boccio, S. Bolouki, X. Hu, et al. *Learning to Route LLMs with Confidence Tokens*. arXiv:2410.13284, 2024.  
[9] W. Jitkrittum, H. Narasimhan, A. S. Rawat, J. Juneja, C. Wang, Z. Wang, et al. *Universal Model Routing for Efficient LLM Inference*. arXiv:2502.08773, 2025.  
[10] H. Li, Y. Zhang, Z. Guo, C. Wang, S. Tang, Q. Zhang, et al. *LLMRouterBench: A Massive Benchmark and Unified Framework for LLM Routing*. arXiv:2601.07206, 2026.  
[11] K. Mei, W. Xu, M. Guo, S. Lin, and Y. Zhang. *OmniRouter: Budget and Performance Controllable Multi-LLM Routing*. ACM SIGKDD Explorations Newsletter, 2025.  
[12] N. Guha, M. F. Chen, T. Chow, I. S. Khare, and C. Ré. *Smoothie: Label Free Language Model Routing*. arXiv:2412.04692, 2024.  
[13] J. Su, F. Lin, Z. Feng, H. Zheng, T. Wang, Z. Xiao, et al. *CP-Router: An Uncertainty-Aware Router Between LLM and LRM*. arXiv:2505.19970, 2025.  
[14] S. Hao, H. Zeng, H. Wei, and B. Jing. *RACER: Risk-Aware Calibrated Efficient Routing for Large Language Models*. arXiv:2603.06616, 2026.  
[15] V. Kotte. *UCCI: Calibrated Uncertainty for Cost-Optimal LLM Cascade Routing*. arXiv:2605.18796, 2026.  
[16] S. R. Kasa, S. K. Kasa, and K. Gupta. *CopRoute: Dependence-Aware Conformal Routing for Language Models*. arXiv:2610.13276, 2026.  
[17] M. Hu, Q. Zhan, Z. Chen, Z. Yao, Z. Dong, J. Yi, et al. *When the Cheapest Feasible Router Fails: Auditing Deployment Commitments in Cost-Aware LLM Routing*. arXiv:2611.20417, 2026.  
[18] P. Panda, R. Magazine, C. Devaguptapu, S. Takemori, and V. Sharma. *Adaptive LLM Routing under Budget Constraints*. arXiv:2508.21141, 2025.  
[19] A. Taberner-Miller. *ParetoBandit: Budget-Paced Adaptive Routing for Non-Stationary LLM Serving*. arXiv:2604.00136, 2026.  
[20] A. Anjarlekar, R. Etesami, and R. Srikant. *Chance-Constrained Personalized LLM Routing with Online Preference Learning*. arXiv:2610.22695, 2026.  
[21] H. Qin, S. H. Yu, Y. Zhang, and Z.-H. Zhang. *Pathwise-Budgeted LLM Routing: Online Allocation with K-Bit Tail-Cost Learning*. arXiv:2611.05835, 2026.  
[22] Z. Zhai, B. Li, B. Xiao, M. Li, and X. Wang. *Adaptive Test-Time Compute Allocation for Reasoning LLMs via Constrained Policy Optimization*. arXiv:2604.14853, 2026.  
[23] A. Badanidiyuru, R. Kleinberg, and A. Slivkins. *Bandits with Knapsacks*. FOCS, 2013.  
[24] S. Balseiro, H. Lu, and V. Mirrokni. *The Best of Many Worlds: Dual Mirror Descent for Online Allocation Problems*. Operations Research, 71(1):101–119, 2023.  
[25] N. Immorlica, K. A. Sankararaman, R. E. Schapire, and A. Slivkins. *Adversarial Bandits with Knapsacks*. Journal of the ACM, 2022.  
[26] S. Liu, J. Jiang, and X. Li. *Non-Stationary Bandits with Knapsacks*. NeurIPS, 2022.  
[27] B. Lucier, S. Pattathil, A. Slivkins, and M. Zhang. *Autobidders with Budget and ROI Constraints: Efficiency, Regret, and Pacing Dynamics*. COLT, 2024.  
[28] O. Ledoit and M. Wolf. *A well-conditioned estimator for large-dimensional covariance matrices*. Journal of Multivariate Analysis, 88(2):365–411, 2004.  
[29] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger. *On Calibration of Modern Neural Networks*. arXiv:1706.04599, 2017.  
[30] Y. Ovadia, E. Fertig, J. Ren, Z. Nado, D. Sculley, S. Nowozin, et al. *Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift*. arXiv:1906.02530, 2019.  
[31] Y. Sun, Y. Ming, X. Zhu, and Y. Li. *Out-of-Distribution Detection with Deep Nearest Neighbors*. arXiv:2204.06507, 2022.  
[32] J. Yang, K. Zhou, Y. Li, and Z. Liu. *Generalized Out-of-Distribution Detection: A Survey*. International Journal of Computer Vision, 2024.  
[33] J. Traub, T. J. Bungert, C. T. Lüth, M. Baumgartner, K. H. Maier-Hein, L. Maier-Hein, et al. *Overcoming Common Flaws in the Evaluation of Selective Classification Systems*. arXiv:2407.01032, 2024.  
[34] F. Wilcoxon. *Individual Comparisons by Ranking Methods*. Biometrics Bulletin, 1945.  
[35] T. Feng, H. Zhang, Z. Lei, P. Han, M. Patwary, M. Shoeybi, B. Catanzaro, and J. You. *FusionFactory: Fusing LLM Capabilities with Multi-LLM Log Data*. arXiv:2507.10540, 2025.  
[36] Y. Russac, C. Vernade, and O. Cappé. *Weighted Linear Bandits for Non-Stationary Environments*. NeurIPS, 2019.  
[37] M. E. Salgado, G. C. Goodwin, and R. H. Middleton. *Modified Least Squares Algorithm Incorporating Exponential Resetting and Forgetting*. International Journal of Control, 47(2):477–491, 1988.  
[38] B. Lai and D. S. Bernstein. *Generalized Forgetting Recursive Least Squares: Stability and Robustness Guarantees*. IEEE Transactions on Automatic Control, 69(11):7646–7661, 2024.  
[39] L. Li, W. Chu, J. Langford, and R. E. Schapire. *A Contextual-Bandit Approach to Personalized News Article Recommendation*. WWW, 2010.  
[40] A. Buja, T. Hastie, and R. Tibshirani. *Linear Smoothers and Additive Models*. The Annals of Statistics, 17(2):453–555, 1989.  
[41] S. Agrawal and N. R. Devanur. *Linear Contextual Bandits with Knapsacks*. NeurIPS, 2016.  
[42] H. Chen, X. Liu, J. Jiang, B. He, and X. Liu. *Token-Budget-Aware Pool Routing for Cost-Efficient LLM Inference*. arXiv:2604.09613, 2026.  
[43] C. H. Lee and P. Wong. *Drift-Aware LLM Routing with Sparse Contexts and Shared Budgets*. arXiv:2609.00662, 2026.  
[44] Y. Li, Z. Gao, and L. V. S. Lakshmanan. *WISERouter: LLM Routing with Workload Budget Constraint*. arXiv:2607.23765, 2026.  
[45] H. Woisetschläger, A. Mammadli, R. Zhang, and S. Wang. *Cost-Optimal LLM Routing with Limited User Feedback under User Satisfaction Guarantees*. arXiv:2606.19376, 2026.  
[46] G. Lai and H.-J. Ye. *When LLM Routers Overpay: The Cost of Strong-Model Preference*. arXiv:2602.03478, 2026.  
[47] W. Wei, T. Yang, H. Chen, Y. Zhao, F. Dernoncourt, R. A. Rossi, and H. Eldardiry. *Learning to Route LLMs from Bandit Feedback: One Policy, Many Trade-offs*. arXiv:2510.07429, 2025.  
[48] Z. Guo, W. Bai, and J. Jin. *Pricing Online LLM Services with Data-Calibrated Stackelberg Routing Game*. arXiv:2511.09062, 2025.  
[49] T. R. Fortescue, L. S. Kershenbaum, and B. E. Ydstie. *Implementation of self-tuning regulators with variable forgetting factors*. Automatica, 17(6):831–835, 1981.  
[50] R. M. Johnstone, C. R. Johnson, R. R. Bitmead, and B. D. O. Anderson. *Exponential convergence of recursive least squares with exponential forgetting factor*. Systems & Control Letters, 2(2):77–82, 1982.  
[51] R. Kulhavý and M. Kárný. *Tracking of slowly varying parameters by directional forgetting*. IFAC World Congress, 17:687–692, 1984.  
[52] S. Bittanti, P. Bolzern, and M. Campi. *Convergence and exponential convergence of identification algorithms with directional forgetting factor*. Automatica, 26(5):929–932, 1990.  
[53] E. Horita, K. Sumiya, H. Urakami, and S. Mitsuishi. *A Leaky RLS Algorithm: Its Optimality and Implementation*. IEEE Transactions on Signal Processing, 52(10):2924–2936, 2004.  
[54] G. J. Bierman. *Factorization Methods for Discrete Sequential Estimation*. Academic Press, 1977.  
[55] G. C. Goodwin and K. S. Sin. *Adaptive Filtering, Prediction and Control*. Prentice Hall, 1984.  
[56] P. A. Ioannou and J. Sun. *Robust Adaptive Control*. Prentice Hall, 1996.  
[57] L. Ljung. *System Identification: Theory for the User* (2nd ed.). Prentice Hall, 1999.  
[58] A. H. Sayed. *Adaptive Filters*. Wiley-IEEE Press, 2008.
