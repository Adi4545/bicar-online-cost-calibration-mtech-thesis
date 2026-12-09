# Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength

**[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]**  
*[Department / Institution — TO BE COMPLETED BY CANDIDATE / SUPERVISOR]*  
M.Tech Computer Science / Artificial Intelligence Research Manuscript  
November 26, 2026

---

## Abstract

Production large language model (LLM) gateways route prompts across model portfolios whose per-query API costs span two orders of magnitude ($72\times$ to $352\times$), subject to cumulative dollar budgets. Offline routers fail when prompt domains or API tariffs shift, whereas prior online budget-paced routers assume ground-truth quality labels arrive after every request. Production gateways rarely observe online quality labels, yet every API call returns exact token counts and realized dollar bills. We prove that running standard primal–dual, exponential moving average (EMA), or pathwise pacers label-free exposes them to *heterogeneous cost-shift blindness*. A scalar shadow price absorbs uniform global scaling (Observation 1), yet incurs strictly positive asymptotic regret whenever realized-to-predicted cost ratios vary across models or domains (Theorem 1). This mismatch causes cross-slice starvation, concavity-driven oscillation loss, and unavoidable single-call budget tail breaches under heavy-tailed reasoning bills (Propositions 2–5). Across 40,785 paired method-runs spanning 4,755 unique routing streams on SPROUT, RouterBench, later-acquired external (same-pipeline, not blind) FusionBench, and AutoBench-2026-10, we compare three sub-millisecond receipt-only calibrators under clustered Holm–Bonferroni inference. Although hierarchical Billing-Calibrated Routing (`BiCaR-Hier`) reduces log-cost error most broadly, simpler per-model exponentially weighted moving average (`EWMA-PM`) beats `BiCaR-Hier` on 8 of 9 tariff-shock models (exploratory pooled Wilcoxon $p = 0.012$; confirmatory single-suite $p_{\mathrm{Holm}} = 0.375$ at $n=5$ and $1.00$ at $n=4$) and directionally on later-acquired mixed-domain shifts ($6/8$ domains, $p = 0.46$). We trace this reversal analytically to slower forgetting and $43.4\%$ alternating-update shared-intercept spillover. These results define a two-regime deployment rule: use `EWMA-PM` for tariff drift and shared linear calibration (`BiCaR-Shared`, $1.69\,\text{ms/query}$ end-to-end versus $19.84\,\text{ms/query}$ for gradient-boosted trees, while beating trees by $+0.95$ to $+2.10$ percentage points [pp] in absolute later-acquired-benchmark accuracy) for shared prompt-structure shifts. Four explicit limits bound this rule: nonlinear backbone attenuation, passive price-cut blindness, inverted reasoning cost–quality correlation, and heavy-tailed single-call overruns.

---

## 1. Introduction

Serving gateways that manage multiple large language models (LLMs) must balance answer quality against strict operating budgets. Modern model pools combine compact open-weight endpoints, mid-tier chat models, and expensive long-reasoning models (LRMs). Across major benchmarks, mean per-query application programming interface (API) cost spans $72.0\times$ on RouterBench [1], $119.0\times$ on the SPROUT routing benchmark (`o3-mini` edition) [5], and $352.5\times$ across 20 frontier models in AutoBench-2026-10. Offline routers learn predictors of each model's quality and cost, then fix a tradeoff penalty $\lambda$ on historical validation data [2, 3, 4, 5, 11]. Deployment shifts quickly break static calibration—including longer out-of-distribution (OOD) answers, inflated few-shot templates, and mid-flight API price hikes. Under these shifts, static routers exhaust budgets early and fall back to the cheapest model on $27.2\%$ to $40.6\%$ of requests.

Online budget pacers avoid early exhaustion by adjusting a dynamic per-dollar penalty—the *dual shadow price* $\lambda_t$—using realized spend feedback from prior queries [18, 19, 21, 24]. Whenever spending outpaces target, $\lambda_t$ rises and steers traffic toward cheaper models; when slack grows, $\lambda_t$ relaxes. Existing online budget-paced routers, however, assume that ground-truth quality or preference labels $y_t$ arrive after each request [18, 19, 20, 21]. In production multi-tenant gateways, online correctness labels are rarely available, and automated LLM judges add steep latency and evaluation bias. By contrast, *every API completion returns exact token counts and the realized dollar invoice $c_t$ immediately and free of charge*.

This asymmetry defines the **label-free online budget-constrained routing** problem. Quality and cost predictors $(\hat{q}_m(x), \hat{c}_m(x))$ are trained offline on historical in-distribution (ID) prompts and frozen before deployment. Before calling an LLM (*ex-ante*), the router observes only the prompt $x_t$ and its frozen predictions. After completion (*ex-post*), the router sees only the realized dollar bill $c_t$ of the chosen model $m_t$, with zero online quality labels. The simplest label-free baseline strips quality updates from a primal–dual (PD) pacer, selecting $m_t = \arg\max_m [\hat{q}_m(x_t) - \lambda_t \hat{c}_m(x_t)]$ and updating $\lambda_t$ solely from realized spend residuals $c_t - b$.

In this paper, we show that label-free scalar pacing suffers from a fundamental geometric failure we term **Heterogeneous Cost-Shift Blindness**. Across 10 leave-one-domain-out (LODO) folds—where an entire prompt category is held out during offline training—the realized-to-predicted cost ratio $\rho_m(x) = c_m(x)/\hat{c}_m(x)$ does not shift uniformly. Median per-model OOD ratios span $0.29\times$ to $12.03\times$ (Figure 1b). Short code prompts (Mostly Basic Python Problems [`MBPP`], median 87 characters) elicit long outputs that underprice bills by $4.11\times$ to $12.03\times$. Long factual question-answering (QA) contexts (`RAGBench`, median 3,034 characters) yield brief answers that overprice bills by $0.32\times$ to $0.74\times$. Chinese–Japanese–Korean (CJK) prompts trigger uneven UTF-8 byte-fallback tokenization across models, and mid-stream API price hikes multiply one model's cost by $3\times$ to $5\times$ while competitors stay flat. A single scalar shadow price $\lambda_t$ absorbs uniform scaling cleanly, yet cannot fix opposite mispricings across models or interleaved prompt slices simultaneously.

![Figure 1: (a) Online Billing-Calibrated Routing (BiCaR) label-free loop: ex-ante cost estimates are multiplicatively calibrated from realized dollar invoices before entering any drop-in budget pacer, with zero online quality labels (panel notation maps to standardized symbols z_t, g_t, c_hat_eff, and Proposition 4 in Section 3). (b) Empirical cost-shift heterogeneity across 10 held-out domains (0.29x to 12.03x; inter-model spread up to 3.90x) versus the uniform 4.87x to 4.94x RouterBench 0-to-5-shot shift (1.43% spread).](../results/figures/fig1_architecture_kkt_geometry.png)

To determine how far lightweight, receipt-only online Billing-Calibrated Routing (`BiCaR`) can solve this pathology—and where hard structural limits arise—we ask four research questions:

- **RQ1 (Theory):** When does label-free scalar pacing remain optimal versus incur irreducible Karush–Kuhn–Tucker (KKT) regret, and can any ex-ante routing mask enforce a strict hard spending cap under heavy-tailed reasoning bills?
- **RQ2 (Model Complexity vs. Simplicity):** Does hierarchical contextual calibration (`BiCaR-Hier`) outperform simpler per-model exponentially weighted moving average (`EWMA-PM`) and shared contextual linear calibration (`BiCaR-Shared`) on downstream routing accuracy across blind domain shifts and API tariff shocks?
- **RQ3 (Predictor Strength & Regime Structure):** How do offline predictor capacity (fast linear Ridge versus nonlinear gradient-boosted trees) and residual variance structure govern both absolute accuracy and online calibration gains?
- **RQ4 (Operational Boundaries & Stability):** Why do unregularized online estimators diverge over long horizons, and which deployment conditions defeat passive receipt-only calibration?

Our study makes three primary contributions:

1. **Structural Theory of Label-Free Billing Shift (Section 3):** We prove an exact dichotomy between uniform scalar invariance (Observation 1) and heterogeneous KKT impossibility for static and mixed-stream adaptive pacers (Theorem 1). We also establish cross-slice starvation (Proposition 2), oscillation loss (Proposition 3), prior-art-credited discounted-ridge stability versus recursive least squares (RLS) wind-up (Proposition 4 and Corollary 4.1), and ex-ante hard-cap impossibility (Proposition 5).
2. **Mechanistic Diagnosis of Hierarchical Failure (Sections 4 and 6.3):** Evaluating 40,785 paired method-runs across 4,755 unique streams under clustered Holm–Bonferroni testing shows that simpler `EWMA-PM` beats coupled `BiCaR-Hier` on routing accuracy across 8 of 9 tariff-shock models (exploratory pooled $p = 0.012$) and directionally on later-acquired mixed-domain shifts. We prove analytically that alternating Gauss–Seidel updates slow early shock separation by $3.2\times$ to $3.7\times$ and leak $43.4\%$ of a single model's price hike onto unchanged models.
3. **Regime-Boundary Deployment Map and Four Limits (Sections 5–7):** Combining 2-way Analysis of Variance (ANOVA), later-acquired external (same-pipeline, not blind) FusionBench validation, and single-threaded CPU timing yields an operational rule. Deploy `EWMA-PM` for tariff drift and `BiCaR-Shared` with linear Ridge backbones ($1.69\,\text{ms/query}$, $11.7\times$ faster than trees with $+0.95$ to $+2.10\,\text{pp}$ higher absolute LODO accuracy) for shared prompt-structure shifts, bounded by four explicit failure limits.

The remainder of the paper proceeds as follows. Section 2 situates our work along three assumption axes. Section 3 develops the theoretical framework, and Section 4 presents the receipt-only calibration family. Section 5 details our four-study protocol and clustered statistical inference. Section 6 reports empirical findings, root-cause proofs, and negative boundaries, and Section 7 synthesizes practical deployment guidance and limitations.

---

## 2. Related Work and Positioning

Prior cost-aware LLM routing work divides along three operational axes (Table 1): online cumulative budget pacing, label-free online operation, and numerical stability under sparse non-stationary features.

### Offline Multi-LLM Routing, Cascades, and Uncertainty Calibration

Early serving systems showed that routing or cascading across cheap and frontier models saves substantial cost without losing average accuracy, pioneered by FrugalGPT [7] and AutoMix [6]. Standardized benchmarks—RouterBench [1], SPROUT [5], FusionBench [35], and LLMRouterBench [10]—catalyzed supervised routers including Hybrid LLM [3], RouteLLM [2], unified routing–cascading [4], Universal Model Routing [9], OmniRouter [11], and minimax-optimal CARROT [5]. Recent studies examine offline strong-model overpayment (EquiRouter [46]) and provider-side Stackelberg leader–follower pricing games (PriLLM [48]). A parallel thread calibrates quality uncertainty or risk through confidence tokens [8], standard-versus-reasoning routing (CP-Router [13]), risk-aware RACER [14], calibrated cascades (UCCI [15]), distribution-free conformal routing (CopRoute [16]), and deployment-commitment auditing (MARC [17]). Because these client-side methods freeze cost predictors and tradeoff multipliers before deployment, none adapt online to realized bills when prompt domains or API tariffs change.

### Online Budget-Paced Allocation and Label-Free Routing

Online resource allocation builds on stochastic [23], contextual [41], adversarial [25], and non-stationary [26] Bandits with Knapsacks (BwK), alongside dual mirror descent [24] and budget-paced autobidding [27]. Recent LLM routers adapt these controllers to token budgets. PILOT [18] and BaRP [47] couple contextual bandits with preference feedback, ParetoBandit [19] applies exponential moving average (EMA) primal–dual pacing with geometric forgetting for price shifts, and Anjarlekar et al. [20] enforce preference-based chance constraints. Meanwhile, ADP-HT [21] introduces pathwise remaining-budget pacing with tail-cost learning, Zhai et al. [22] budget reasoning compute, and DR-Sparse [43], WISERouter [44], and SLARouter [45] learn from shadow audits, reward means, or binary user satisfaction. All of these online budget routers assume online correctness, reward, or satisfaction labels $y_t$.

In the label-free regime, Smoothie [12] routes without quality labels using weak-supervision latent modeling across candidate completions, without cumulative budget pacing or online cost calibration. In a different problem—dispatching requests between GPU pools of a homogeneous `vLLM` fleet—Liu et al. [42] learn a per-category bytes-to-token ratio online by an exponential moving average of post-call `usage.prompt_tokens` feedback; the receipt-driven EMA correction mechanism is therefore not new, although that work does not select among priced LLMs under a cumulative dollar budget. Building on this label-free setting, we isolate the KKT geometry of heterogeneous cost shifts under cumulative budgets, prove why hierarchical coupling trails per-model smoothing under price drift, and map exact deployment boundaries across predictor strengths.

### Dataset Shift, Regularized Recursive Estimation, and Additive Backfitting

Predictive models degrade sharply under distribution shift [29, 30], motivating geometric OOD detection [31, 32] and disciplined selective-classification evaluation [33]. For online linear estimation itself, we build directly on classical adaptive control and bandit theory. System identification theory established that unregularized forgetting-factor RLS suffers exponential covariance wind-up whenever features lack persistency of excitation (continuously active inputs spanning all directions) [50, 55, 57]. Classical remedies include variable and directional forgetting [49, 51, 52] and leaky or exponentially reset regularization—EFRA [37], $\sigma$-modification [56], Leaky RLS [53], and GF-RLS [38]. Related approaches include discounted bandit ridge regression (D-LinUCB [36]), covariance shrinkage [28], and numerically factorized UD/QR matrix updates [54, 58]. Similarly, additive shared-plus-per-model estimation in `BiCaR-Hier` parallels Hybrid LinUCB [39] and additive backfitting [40]—a connection that directly explains its alternating-update intercept spillover during single-model price hikes.

| Routing Paradigm | Representative Works | Cumulative Budget Pacing | Label-Free Online | Online Cost Calibration | Regime & Stability Analysis |
|---|---|:---:|:---:|:---:|:---:|
| Offline Routers & Cascades | FrugalGPT [7], RouteLLM [2], CARROT [5], OmniRouter [11] | No | N/A | No | Offline Pareto only |
| Risk & Uncertainty Routers | CP-Router [13], RACER [14], UCCI [15], MARC [17] | No | Partial | No | Offline risk bounds |
| Online Labeled BwK Routers | PILOT [18], ParetoBandit [19], ADP-HT [21], WISERouter [44] | Yes | No | Labeled | Regret with online $y_t$ |
| Label-Free Consensus / Pool EMA | Smoothie [12], Dual-Pool [42] | Per-request / Pool | Yes | Unbudgeted / EMA | Serving throughput |
| **This Work (`BiCaR` Study)** | **KKT Theory + `EWMA-PM` / `BiCaR-Shared` / `BiCaR-Hier`** | **Yes (drop-in)** | **Yes (100%)** | **Receipt-only** | **KKT + ANOVA + 4 Limits** |

*Table 1: Positioning of this study along operational assumption axes relative to prior multi-LLM routing literature.*

---

## 3. Theoretical Framework: Heterogeneous Cost-Shift Blindness

Consider the physical serving loop before introducing formal notation. Prompts arrive sequentially over steps $t = 1, \dots, T$ under a total dollar budget $B = Tb$. Before invoking any model, frozen offline predictors estimate each model's answer quality $\hat{q}_m(x_t)$ and dollar cost $\hat{c}_m(x_t)$. The router selects one model $m_t$, sends the prompt, and receives the response together with the exact realized dollar bill $c_t$. It never observes online answer correctness $y_t$, nor what unchosen models would have charged. Table 2 summarizes our collision-free notation.

| Symbol | Meaning | Symbol | Meaning |
|---|---|---|---|
| $\mathcal{M} = \{1,\dots,M\}$ | Candidate LLM portfolio; $m_0$ cheapest fallback | $\rho_m(x) = c_m(x)/\hat{c}_m(x)$ | Realized-to-predicted billing ratio |
| $q_m(x), \hat{q}_m(x) \in [0,1]$ | True and ex-ante predicted answer quality | $\delta_m(x) = \ln \rho_m(x)$ | True log-billing residual (nats, natural-log units) |
| $c_m(x), \hat{c}_m(x) > 0$ | Realized and ex-ante predicted dollar cost | $z_t \in [-B_z, B_z]$ | Clipped observed log-billing residual |
| $y_t$ | Unobserved online quality label (never used) | $\psi_t \in \mathbb{R}^{19},\; \psi_{m,t} \in \mathbb{R}^{2}$ | Shared ($d_{\mathrm{sh}}=19$) and per-model ($d_m=2$) cues |
| $b > 0,\; B = Tb$ | Per-query and total horizon dollar budget | $A_{\mathrm{sh}}, g_{\mathrm{sh}}, w_{\mathrm{sh}}$ | Discounted Gram matrix, right-hand-side (RHS) vector, weights |
| $\mathrm{Spend}/B = C_{\mathrm{cum}}/B$ | Realized cumulative spend divided by total budget | $\gamma, \mu$ | Forgetting factor and undecayed ridge anchor |
| $\lambda_t \ge 0,\; \eta > 0$ | Dual shadow price and dual pacing step size | $\kappa_{\mathrm{sh}}, \kappa_m$ | Steady-state shrinkage products $(1-\gamma)\mu$ |
| $n_{\mathrm{rem},t} = T - t + 1$ | Queries remaining from step $t$ onward (1-indexed) | $r_S$ | Spearman rank correlation coefficient |

*Table 2: Standardized, collision-free mathematical notation used throughout the paper (with $\perp\!\!\!\perp$ denoting statistical independence and $\perp$ denoting vector orthogonality).*

Let $\mathcal{F}_{t-1} := \sigma(\{(x_s, m_s, c_{s, m_s})\}_{s=1}^{t-1})$ denote the history available before query $t$ arrives: past prompts, selected models, and realized dollar bills, with no future lookahead and no quality labels. A label-free policy selects $m_t \in \mathcal{M}$ using only $\mathcal{F}_{t-1}$ and the incoming prompt $x_t$.

### 3.1 Exact 1D Convex Dual Benchmark

*Intuition.* Suppose an offline oracle knows every query's true quality and bill in advance and wants to maximize total accuracy within budget $B$. Optimizing over $T$ queries appears high-dimensional, yet because only one scalar budget links all queries, it collapses to picking a single "bang-for-the-buck" cutoff $\lambda^*$. At that cutoff, every query simply selects the model maximizing $(\text{quality} - \lambda^* \cdot \text{cost})$.

Formally, let $c_{\min} := \frac{1}{T}\sum_{t=1}^T \min_m c_{t,m}$ and define the offline fractional linear program (LP) over per-query probability simplex vectors $p_t \in \Delta_M$ (nonnegative weights summing to 1):

$$\mathrm{OPT}(b) := \max_{\{p_t \in \Delta_M\}_{t=1}^T} \left\{ \frac{1}{T}\sum_{t=1}^T \sum_{m=1}^M p_{t,m} q_{t,m} \;\middle|\; \frac{1}{T}\sum_{t=1}^T \sum_{m=1}^M p_{t,m} c_{t,m} \le b \right\}. \tag{1}$$

**Proposition 1 (Exact 1D Convex Dual of $\mathrm{OPT}(b)$).** *For every feasible budget $b \ge c_{\min}$, Equation (1) satisfies strong duality:*

$$\mathrm{OPT}(b) = \min_{\lambda \ge 0} h(\lambda; b), \qquad h(\lambda; b) := \lambda b + \frac{1}{T}\sum_{t=1}^T \max_{m \in \mathcal{M}}\big(q_{t,m} - \lambda c_{t,m}\big), \tag{2}$$

*where $h(\lambda; b)$ is convex, piecewise linear, and minimized at a finite $\lambda^* \ge 0$. Because one budget couples $T$ simplex blocks, an optimal basic solution is deterministic on at least $T - 1$ queries ($O(1/T)$ integrality gap). Assume $x \sim \mathcal{P}$ satisfies Slater's strict feasibility condition $b > \mathbb{E}[\min_m c_m(x)]$ (strictly positive budget slack above the cheapest policy). Then the population frontier $Q^*(b) = \inf_{\lambda \ge 0}\{\lambda b + \mathbb{E}_x[\max_m(q_m(x) - \lambda c_m(x))]\}$ is attained by policy $\Pi^*$ and dual price $\lambda^* \ge 0$ if and only if they satisfy pointwise Lagrangian maximality, budget feasibility, and complementary slackness (either the budget binds tightly or $\lambda^* = 0$).*

### 3.2 Uniform Scalar Invariance Versus Heterogeneous KKT Impossibility

*Intuition.* Before proving when scalar pacing fails, we note when it works effortlessly. Suppose every prompt and model suddenly costs $5\times$ more than predicted (for example, when five identical few-shot examples wrap every prompt). Uniform scaling merely changes currency units: multiplying $\lambda$ by $5$ restores identical routing choices on every query.

**Observation 1 (Uniform Cost-Shift Scalar Invariance).** *Assume accurate quality predictions ($\hat{q}_m = q_m$), an almost-everywhere unique maximizer at $\lambda^*$, and a non-saturating dual ceiling ($\tilde{\lambda} < \lambda_{\max}$). Suppose costs scale uniformly by $\rho_m(x) \equiv \alpha > 0$, so $c_m(x) = \alpha \hat{c}_m(x)$ for all $x, m$. Define the rescaled uncalibrated dual $\tilde{h}(\tilde{\lambda}; b/\alpha) := \tilde{\lambda}(b/\alpha) + \mathbb{E}_x[\max_m(q_m(x) - \tilde{\lambda}\hat{c}_m(x))]$. Setting $\tilde{\lambda} := \alpha \lambda^*$ preserves identical pointwise maximizers $\arg\max_m \{q_m(x) - \tilde{\lambda}\hat{c}_m(x)\} = \arg\max_m \{q_m(x) - \lambda^* c_m(x)\}$, satisfies dual equivalence $\tilde{h}(\alpha\lambda; b/\alpha) = h(\lambda; b)$, and incurs zero asymptotic KKT regret ($\Delta Q_{\mathrm{KKT}}^{\mathrm{unif}} = 0$).*

*Intuition for Theorem 1.* Think of the shadow price $\lambda_t$ as a single global volume knob penalizing expensive models. Now suppose short code prompts cost $6\times$ more than predicted (long outputs), while long factual-QA prompts cost $2\times$ less than predicted (brief answers). Turning $\lambda_t$ upward fixes code prompts, but makes QA prompts appear artificially overpriced. Turning $\lambda_t$ downward fixes QA, but lets code prompts burn the budget. When both slices arrive interleaved—or when one model triples in price while rivals stay flat—no single scalar $\lambda$ can align both decisions simultaneously.

To formalize this geometry, define the *supporting-hyperplane gap* $\Delta_{\mathrm{Lag}}(x, m; \lambda^*) := \max_k (q_k(x) - \lambda^* c_k(x)) - (q_m(x) - \lambda^* c_m(x)) \ge 0$. Geometrically, a tangent line of slope $\lambda^*$ touches the top of query $x$'s true quality–cost envelope, and $\Delta_{\mathrm{Lag}}$ measures how far below that optimal line model $m$ falls. Using $\langle \Pi(x), q(x) \rangle := \sum_m \Pi_m(x) q_m(x)$, strong duality immediately yields an exact decomposition (proof in Appendix A).

**Lemma 1 (Exact Supporting-Hyperplane Regret Identity).** *For every budget-feasible policy $\Pi$ with $\mathbb{E}_x[\langle \Pi(x), c(x) \rangle] \le b$,*

$$Q^*(b) - \mathbb{E}_x\big[\langle \Pi(x), q(x) \rangle\big] = \lambda^*\big(b - \mathbb{E}_x[\langle \Pi(x), c(x) \rangle]\big) + \mathbb{E}_x\left[\sum_{m=1}^M \Pi_m(x)\,\Delta_{\mathrm{Lag}}(x, m; \lambda^*)\right]. \tag{3}$$

When ex-ante quality predictions also err ($\hat{q}_m \neq q_m$), Equation (3) separates regret into an offline quality-ranking misspecification term plus the cost-warping gap $\Delta_{\mathrm{Lag}}$; calibrating costs therefore improves routing whenever offline quality rankings remain positively aligned with true OOD quality. For any pair $(i, j)$ with $\hat{c}_j(x) > \hat{c}_i(x)$, let $r_{i \to j}^{\mathrm{hat}}(x) := (q_j(x) - q_i(x))/(\hat{c}_j(x) - \hat{c}_i(x))$ denote the *perceived* quality gain per predicted dollar. An uncalibrated scalar router ranks models by $q_m(x) - \lambda \hat{c}_m(x) = q_m(x) - (\lambda/\rho_m(x))c_m(x)$, warping the supporting slope unevenly across queries and models. Let $c_{\max}^{\mathrm{opt}} := \mathbb{E}_x[\min_{m \in \arg\max_k q_k(x)} c_m(x)]$ denote the expected cost of always choosing the highest-quality model.

**Theorem 1 (Heterogeneous Cost-Shift KKT Impossibility and Mixing Scope).** *Assume $\hat{q}_m = q_m$ and a binding budget $b \in (c_{\min}, c_{\max}^{\mathrm{opt}})$ with $\lambda^* > 0$. Suppose $\rho_m(x)$ has active-boundary heterogeneity with measurable positive-probability prompt regions $\mathcal{S}_{\mathrm{low}}, \mathcal{S}_{\mathrm{high}} \subseteq \mathcal{X}$, margin $\varepsilon > 0$, and thresholds $0 < \tau_{\mathrm{low}} < \tau_{\mathrm{high}}$:*
1. *On $\mathcal{S}_{\mathrm{low}}$, some upgrade pair $(i,j)$ with $\hat{c}_j(x) > \hat{c}_i(x)$ has $j$ uniquely KKT-optimal ($\Delta_{\mathrm{Lag}}(x,m;\lambda^*) \ge \varepsilon$ for all $m \neq j$), yet perceived gain $r_{i \to j}^{\mathrm{hat}}(x) \le \tau_{\mathrm{low}}$.*
2. *On $\mathcal{S}_{\mathrm{high}}$, some pair $(i',j')$ with $\hat{c}_{j'}(x) > \hat{c}_{i'}(x)$ has $i'$ uniquely KKT-optimal ($\Delta_{\mathrm{Lag}}(x,m;\lambda^*) \ge \varepsilon$ for all $m \neq i'$), yet $r_{i' \to j'}^{\mathrm{hat}}(x) \ge \tau_{\mathrm{high}}$.*

*Let $m_{\mathrm{uncal}}(x; \lambda) \in \arg\max_m \{q_m(x) - \lambda \hat{c}_m(x)\}$. Then:*
1. *(Static Scalar Impossibility)* *For every budget-feasible scalar $\lambda \ge 0$,*
   $$\Delta Q_{\mathrm{KKT}}(\lambda) := Q^*(b) - \mathbb{E}_x\big[q_{m_{\mathrm{uncal}}(x;\lambda)}(x)\big] \ge \varepsilon \min\big\{\mathbb{P}(\mathcal{S}_{\mathrm{low}}),\, \mathbb{P}(\mathcal{S}_{\mathrm{high}})\big\} > 0.$$
2. *(Adaptive Trajectory Impossibility on Mixed Streams)* *Consider any adaptive trajectory $\{\lambda_t\}_{t=1}^T$ using only $\mathcal{F}_{t-1}$ that is budget-feasible in expectation ($\frac{1}{T}\sum_{t=1}^T \mathbb{E}[c_{m_{\mathrm{uncal}}(x_t;\lambda_t)}(x_t)] \le b$) on an independent and identically distributed (i.i.d.) stream $x_t \sim \mathcal{P}$ (so $\lambda_t \perp\!\!\!\perp x_t$, holding operationally when single-domain burst length $L \ll 1/\eta$). Its average marginal multiplier law $\bar{\mathcal{L}} := \frac{1}{T}\sum_{t=1}^T \mathrm{Law}(\lambda_t)$ still obeys $\Delta Q_{\mathrm{KKT}}(\bar{\mathcal{L}}) \ge \varepsilon \min\{\mathbb{P}(\mathcal{S}_{\mathrm{low}}), \mathbb{P}(\mathcal{S}_{\mathrm{high}})\} > 0$.*

*Proof Sketch.* Partition $[0, \infty)$ at $\tau_{\mathrm{low}}$. If $\lambda > \tau_{\mathrm{low}}$, then $i$ strictly beats $j$ on $\mathcal{S}_{\mathrm{low}}$ (e.g., overpriced QA queries wrongly downgraded), forcing regret at least $\varepsilon\,\mathbb{P}(\mathcal{S}_{\mathrm{low}})$. If $\lambda \le \tau_{\mathrm{low}} < \tau_{\mathrm{high}}$, then $j'$ strictly beats $i'$ on $\mathcal{S}_{\mathrm{high}}$ (e.g., underpriced code queries wrongly upgraded), forcing regret at least $\varepsilon\,\mathbb{P}(\mathcal{S}_{\mathrm{high}})$. Thus the lower bound holds uniformly for every $\lambda \ge 0$. Swapping expectation order over $\lambda \sim \bar{\mathcal{L}}$ and $x \sim \mathcal{P}$ via Fubini's theorem yields Part (2) whenever $\lambda_t \perp\!\!\!\perp x_t$. (Full proof in Appendix A.)

*Operational Scope Boundary.* Part (2) relies on $\lambda_t \perp\!\!\!\perp x_t$. When traffic arrives in long contiguous single-domain bursts ($L \gtrsim 1/\eta$), scalar pacing tracks the active block over time, reducing pure domain-shift regret. Within-block *model-heterogeneous* shifts—such as a single-model tariff hike or per-model CJK tokenizer inflation—preserve scalar impossibility even as $L \to \infty$.

### 3.3 Cross-Slice Starvation and Oscillation Loss

*Intuition.* Under a shared budget on mixed ID/OOD traffic, uncalibrated pricing does more than add noise. It systematically transfers spending away from one traffic slice onto the other. Unexpectedly costly OOD prompts ($\rho_{\mathrm{OOD}} > \rho_{\mathrm{ID}}$) push $\lambda_t$ upward and starve normal ID queries; unexpectedly cheap OOD prompts ($\rho_{\mathrm{OOD}} < \rho_{\mathrm{ID}}$) appear artificially pricey and starve themselves.

**Proposition 2 (Symmetric Cross-Slice Starvation).** *Consider a mixed stream $\mathcal{P}_{\mathrm{mix}} = (1 - \pi_{\mathrm{OOD}})\mathcal{P}_{\mathrm{ID}} + \pi_{\mathrm{OOD}}\mathcal{P}_{\mathrm{OOD}}$ ($\pi_{\mathrm{OOD}} \in (0,1)$) under shared budget $b$, with $\hat{q}_m = q_m$ and distinct slice-uniform billing multipliers $\rho_m(x) \equiv \rho_s > 0$ for $s \in \{\mathrm{ID}, \mathrm{OOD}\}$ ($\rho_{\mathrm{ID}} \neq \rho_{\mathrm{OOD}}$). Let $C_s(\theta)$ and $Q_s(\theta)$ denote expected spend and quality on slice $s$ under true-cost slope $\theta$. Whenever calibrated $\lambda^* > 0$ and uncalibrated equilibrium $\lambda_{\mathrm{mix}} > 0$ clear the budget tightly with strictly decreasing $C_s$ near $\lambda^*$, $\lambda^*$ lies strictly between $\theta_{\mathrm{ID}} = \lambda_{\mathrm{mix}}/\rho_{\mathrm{ID}}$ and $\theta_{\mathrm{OOD}} = \lambda_{\mathrm{mix}}/\rho_{\mathrm{OOD}}$. When $\rho_{\mathrm{OOD}} > \rho_{\mathrm{ID}}$ (e.g., MBPP code, GSM8K grade-school math), ID prompts lose at least $\lambda^*(C_{\mathrm{ID}}(\lambda^*) - C_{\mathrm{ID}}(\theta_{\mathrm{ID}})) > 0$; symmetrically, when $\rho_{\mathrm{OOD}} < \rho_{\mathrm{ID}}$ (e.g., RAGBench QA, Chinese-Eval, median MMLU-Pro exams), OOD prompts lose at least $\lambda^*(C_{\mathrm{OOD}}(\lambda^*) - C_{\mathrm{OOD}}(\theta_{\mathrm{OOD}})) > 0$.*

*Intuition for Proposition 3.* Accuracy shows diminishing returns as budget rises (a concave frontier). Swinging between overspending and underspending therefore yields lower average quality than steady pacing at the same mean spend.

**Proposition 3 (Concave-Frontier Oscillation Loss).** *The population frontier $Q^*(b)$ is concave and non-decreasing on $[c_{\min}, \infty)$. On a stationary i.i.d. stream ($x_t \perp\!\!\!\perp \lambda_t$), let any dual policy induce random $\lambda_t$, conditional quality $Q(\lambda_t) := \mathbb{E}[q_{m(\lambda_t)}(x) \mid \lambda_t]$, conditional spend $B_t := \mathbb{E}[c_{m(\lambda_t)}(x) \mid \lambda_t]$, and mean spend $\bar{b} := \mathbb{E}[B_t] \le b$. Then $\mathbb{E}[Q(\lambda_t)] \le \mathbb{E}[Q^*(B_t)] \le Q^*(\bar{b}) \le Q^*(b)$, with gap at least $\frac{\alpha_Q}{2}\mathrm{Var}(B_t)$ when $Q^*$ is $\alpha_Q$-strongly concave on the support of $B_t$.*

This concavity penalty motivates conservative dual step sizes ($\eta \le 0.02$), verified empirically in Study 3.

### 3.4 Discounted Ridge Stability and Ex-Ante Hard-Cap Impossibility

*Intuition for Proposition 4.* Online linear calibrators must adapt to recent shifts without blowing up on cues that remain silent for thousands of queries (such as CJK or code markers during English prose). Textbook forgetting-factor RLS updates an inverse covariance matrix $P_t$ via Sherman–Morrison subtraction, dividing silent directions by $\gamma < 1$ on every step. Silent variance grows exponentially as $\gamma^{-t}$ (*covariance wind-up*) until the condition number $\mathrm{cond}_2(P_t)$ exceeds double-precision float64 accuracy ($\sim 4.5 \times 10^{15}$), causing negative eigenvalues and unbounded weight divergence. Maintaining the forward Gram matrix $A_t$ with a fixed, undecayed ridge floor $+\mu I$—a classical estimator from discounted linear bandits [36] and regularized adaptive control [37, 53, 38]—prevents wind-up unconditionally.

**Proposition 4 (Discounted Ridge Spectral Stability [36, 37, 53, 38]).** *Fix dimension $d \ge 1$, forgetting factor $\gamma \in (0,1)$, undecayed ridge anchor $\mu > 0$, residual bound $B_z > 0$, and feature radius $R > 0$. Initialize $A_0 = 0_{d\times d}$, $g_0 = 0_d$, and update $A_t = \gamma A_{t-1} + \psi_t\psi_t^\top$, $g_t = \gamma g_{t-1} + z_t\psi_t$, $w_t = (A_t + \mu I_d)^{-1} g_t$ with $\|\psi_t\|_2 \le R$.*
1. *For every $t \ge 1$, $A_t + \mu I_d$ is unconditionally symmetric positive definite (SPD) with $\lambda_{\min}(A_t + \mu I_d) \ge \mu > 0$ and $\mathrm{cond}_2(A_t + \mu I_d) < 1 + \frac{R^2}{\mu(1-\gamma)}$.*
2. *Whenever $|z_t| \le B_z$ for all $t \ge 1$—which holds identically for `EWMA-PM`, `BiCaR-Shared`, and cross-residual-clipped `BiCaR-Hier`—every iterate obeys $\|g_t\|_2 < \frac{B_z R}{1-\gamma}$ and $\|w_t\|_2 < \frac{B_z R}{\mu(1-\gamma)}$.*

**Corollary 4.1 (Exponential RLS Wind-Up).** *Textbook forgetting-factor RLS initialized at any positive-definite matrix $P_0 \succ 0$ obeys $P_t^{-1} = \gamma^t P_0^{-1} + A_t$. Along any unexcited direction $v \perp \mathrm{span}\{\psi_1,\dots,\psi_t\}$, $v^\top P_t v \ge \lambda_{\min}(P_0)\|v\|_2^2 \gamma^{-t} \to +\infty$, eventually breaking float64 SPD.*

*Intuition for Proposition 5.* Calling a reasoning LLM resembles riding in a taxi whose meter prints the fare only after the ride ends. Even if the router checks its estimated remaining balance before dispatching a query, one unpredicted chain-of-thought (CoT) reasoning loop can arrive with an invoice larger than the entire leftover budget. No pre-call filter can stop an overrun after execution finishes.

**Proposition 5 (Ex-Ante Hard-Cap Impossibility).** *Consider any sequential router choosing $m_t \in \mathcal{M}$ using only past history $\mathcal{F}_{t-1}$ and current prompt $x_t$, where realized bill $c_{t, m_t}$ is revealed ex-post. Whenever a selectable model has positive probability of exceeding the remaining budget ($\mathbb{P}(c_{t, m_t} > B - C_{\mathrm{cum}, t-1} \mid \mathcal{F}_{t-1}, x_t) > 0$), no ex-ante affordability mask based on $\hat{c}_{t,m}$ can guarantee $C_{\mathrm{cum}, T} \le B$ with probability 1. Ex-ante masks therefore act strictly as soft reserve guards; hard spending caps require provider-side `max_tokens` limits or prepaid account stops.*

*Exact Monte Carlo Verification.* We verify these results on a 40,000-query synthetic benchmark (`seed=42`, Table A1 in Appendix A). Observation 1 yields zero KKT gap ($\tilde{\lambda}/\lambda^* = 3.000000$), Theorem 1 yields $+2.07\,\text{pp}$ regret even with true quality labels, and Proposition 2 yields $-4.67\,\text{pp}$ ID starvation ($+6.15\,\text{pp}$ calibrated recovery). For Proposition 4, discounted ridge stays at $\max\|w_t\|_2 = 0.439 \ll 30.62$, while unregularized RLS reaches $\lambda_{\max}(P_{1000}) = 5{,}790.89$ (matching $0.25 \cdot 0.99^{-1000}$ to 15 digits).

---

## 4. Online Receipt-Only Billing Calibration Family

*Intuition for Log-Cost Calibration.* Because billing errors act multiplicatively—a $5\times$ tariff hike or a $4\times$ output-length jump multiplies dollar cost—modeling the natural logarithm $\delta_m(x) = \ln(c_m(x)/\hat{c}_m(x))$ turns multiplicative shifts into additive linear regression. Once an estimator predicts the log-shift $\hat{\delta}_{t,m}$ (in nats, where $+0.21$ nats equals a $e^{0.21} - 1 \approx +23\%$ cost increase), multiplying the offline prediction gives a strictly positive calibrated cost $\hat{c}_{t,m}^{\mathrm{eff}} = \hat{c}_m(x_t)\exp(\hat{\delta}_{t,m})$, clipped to $[c_{\mathrm{lo}}, c_{\mathrm{hi}}] = [-2.2, 2.5]$ to bound multiplicative adjustments to $[0.11\times, 12.2\times]$.

We evaluate three lightweight, label-free calibrators plugged identically into three budget pacers—Primal–Dual (`PD-Base`), Exponential Moving Average (`EMA-Pacer` [19]), and Pathwise (`Pathwise-Pacer` [21]). Primal–dual pacing pairs pointwise model selection (primal) with additive shadow-price updates (dual). Given realized invoice $c_t$ of chosen model $m_t$, every calibrator observes only the clipped log-billing residual

$$z_t := \mathrm{clip}\!\left(\ln\frac{\max(c_t, 10^{-8})}{\max(\hat{c}_{m_t}(x_t), 10^{-8})},\; -B_z,\; B_z\right), \qquad B_z = 3.0. \tag{4}$$

1. **Per-Model Exponentially Weighted Moving Average (`EWMA-PM`):** Stores two scalars $(n_m, s_m)$ per model, updated *only when model $m$ is called*. It uses forgetting factor $\gamma_{\mathrm{pm}} = 0.95$ (event-time half-life $h_{1/2} = \ln 2 / |\ln 0.95| = 13.5$ visits) and shrinkage $\mu_{\mathrm{pm}} = 2.0$ (Equation 5):
   $$n_{m_t} \leftarrow \gamma_{\mathrm{pm}} n_{m_t} + 1, \qquad s_{m_t} \leftarrow \gamma_{\mathrm{pm}} s_{m_t} + z_t, \qquad \hat{\delta}_{t,m}^{\mathrm{EWMA}} = \mathrm{clip}\!\left(\frac{s_m}{n_m + \mu_{\mathrm{pm}}},\; c_{\mathrm{lo}},\; c_{\mathrm{hi}}\right). \tag{5}$$
2. **Shared Contextual Discounted Ridge (`BiCaR-Shared`):** Pools receipts across *all* models to fit one 19-dimensional vector $w_{\mathrm{sh}}$ using $\gamma_{\mathrm{sh}} = 0.992$ and $\mu_{\mathrm{sh}} = 30.0$ (Equation 6). Features comprise an intercept plus 18 standardized, $[-5, 5]$-clipped ex-ante prompt cues: 10 surface statistics (character length, line breaks, code/math symbols, and non-ASCII character ratio—the fraction of non-Latin bytes such as CJK scripts) plus top-8 train-fit Term Frequency–Inverse Document Frequency (TF-IDF) Singular Value Decomposition (SVD) components:
   $$A_{\mathrm{sh}} \leftarrow \gamma_{\mathrm{sh}} A_{\mathrm{sh}} + \psi_t\psi_t^\top, \qquad g_{\mathrm{sh}} \leftarrow \gamma_{\mathrm{sh}} g_{\mathrm{sh}} + z_t\psi_t, \qquad w_{\mathrm{sh}} = (A_{\mathrm{sh}} + \mu_{\mathrm{sh}} I_{19})^{-1} g_{\mathrm{sh}}, \qquad \hat{\delta}_{t,m}^{\mathrm{Sh}} = \mathrm{clip}(\psi_t^\top w_{\mathrm{sh}}, c_{\mathrm{lo}}, c_{\mathrm{hi}}). \tag{6}$$
3. **Hierarchical Shared + Per-Model Discounted Ridge (`BiCaR-Hier`):** Pairs shared vector $w_{\mathrm{sh}} \in \mathbb{R}^{19}$ with a 2D per-model vector $w_m$ over $\psi_{m,t} = [1, \phi_{\mathrm{nonASCII}}(x_t)]^\top$ (intercept plus standardized non-ASCII ratio for CJK tokenizer drift). Alternating Gauss–Seidel residual splitting updates both blocks ($\gamma_m = 0.985, \mu_m = 15.0$, Equation 7 and Algorithm 1):
   $$\hat{\delta}_{t,m}^{\mathrm{Hier}} = \mathrm{clip}\!\big(\psi_t^\top w_{\mathrm{sh}} + \psi_{m,t}^\top w_m,\; c_{\mathrm{lo}},\; c_{\mathrm{hi}}\big), \qquad \hat{c}_{t,m}^{\mathrm{eff}} = \hat{c}_m(x_t)\exp\!\big(\hat{\delta}_{t,m}^{\mathrm{Hier}}\big). \tag{7}$$

In `BiCaR-Hier`, both Gauss–Seidel cross-residuals are clipped to $[-B_z, B_z]$ by default so Proposition 4's norm bound holds unconditionally. Across 3,255 paired runs, this 1-line clip changes accuracy by less than $0.01\,\text{pp}$ ($90\%\text{–}100\%$ exact ties), acting purely as a soundness safeguard. To amortize matrix inversions, Algorithm 1 re-solves the $19\times 19$ shared system every $K_{\mathrm{res}} = 5$ queries after the first 20 warm-up steps.

```text
Algorithm 1: BiCaR-Hier (Drop-In Online Label-Free Billing Calibration, 1-Indexed)
─────────────────────────────────────────────────────────────────────────────────────────
Input: Horizon T, M models, per-query budget b > 0 (B = T*b), fallback m_0 with prior cost c_fb,
       initial shadow price lambda_0, frozen ex-ante (q_hat, c_hat), standardized cues phi(x_t) in [-5,5]^18,
       drop-in pacer in {PD-Base, EMA-Pacer, Pathwise-Pacer} with step size eta.
Defaults: d_sh=19, d_m=2, gamma_sh=0.992, mu_sh=30.0, K_res=5, gamma_m=0.985, mu_m=15.0,
          B_z=3.0, [c_lo, c_hi]=[-2.2, 2.5], b_s=max(b, 1e-6), lambda_max=100/b_s, beta_ema=0.10.
Init: A_sh <- 0_{19x19}, g_sh <- 0_{19}, w_sh <- 0_{19}; for each m: A_m <- 0_{2x2}, g_m <- 0_2, w_m <- 0_2;
      lambda <- clip(lambda_0, 0, lambda_max), e_ema <- 0, C_cum <- 0.

For t = 1, ..., T:
  1. n_rem <- T - t + 1;  B_rem <- B - C_cum;  psi_t <- [1, phi(x_t)^T]^T;  psi_m,t <- [1, phi_nonASCII(x_t)]^T.
  2. If B_rem <= (n_rem - 1)*c_fb + 0.5*c_fb:
       m_t <- m_0                                    // Soft ex-ante reserve guard fallback
     Else:
       delta_m <- clip(psi_t^T w_sh + psi_m,t^T w_m, c_lo, c_hi);  c_eff_m <- c_hat_m(x_t) * exp(delta_m).
       lambda_eff <- clip(lambda * (b / max(B_rem / n_rem, 1e-8))^1.5, 0, lambda_max) if Pathwise else lambda.
       s_m <- q_hat_m(x_t) - lambda_eff * c_eff_m;  a_max <- max(B_rem - (n_rem - 1)*c_fb, c_fb).
       Mask models with c_eff_m > 1.15 * a_max if at least one model remains unmasked;  m_t <- argmax_m s_m.
  3. Invoke model m_t; observe ONLY realized invoice c_t = c_{t, m_t} (quality label y_t is NEVER observed).
     C_cum <- C_cum + c_t.
  4. z_t <- clip(ln(max(c_t, 1e-8) / max(c_hat_{m_t}(x_t), 1e-8)), -B_z, B_z).
  5. z_sh <- clip(z_t - psi_m,t^T w_{m_t}, -B_z, B_z).
     A_sh <- gamma_sh * A_sh + psi_t psi_t^T;  g_sh <- gamma_sh * g_sh + z_sh * psi_t.
     If t mod K_res == 0 or t <= 20: solve (A_sh + mu_sh I_19) w_sh = g_sh.
  6. z_mod <- clip(z_t - psi_t^T w_sh, -B_z, B_z).
     A_{m_t} <- gamma_m * A_{m_t} + psi_m,t psi_m,t^T;  g_{m_t} <- gamma_m * g_{m_t} + z_mod * psi_m,t.
     Solve (A_{m_t} + mu_m I_2) w_{m_t} = g_{m_t}.
  7. Update lambda with projection clip(..., 0, lambda_max):
       PD-Base:        lambda <- clip(lambda + (eta / b_s) * ((c_t - b) / b_s), 0, lambda_max)
       EMA-Pacer:      e_ema  <- (1 - beta_ema)*e_ema + beta_ema*((c_t - b)/b_s);  lambda <- clip(lambda + (eta/b_s)*e_ema, 0, lambda_max)
       Pathwise-Pacer: b_next <- max((B - C_cum)/max(T - t, 1), 1e-8);  lambda <- clip(lambda + (eta/b_s)*((c_t - b_next)/b_s), 0, lambda_max)
─────────────────────────────────────────────────────────────────────────────────────────
```

*Compute, Memory, and Exact Reduction.* In standard dense linear algebra, Algorithm 1 requires roughly 2,200 amortized floating-point operations per query (or under 1,300 exploiting Gram symmetry and Cholesky factorization). Persistent calibration state holds exactly 511 `float64` scalars ($\approx 4.1\,\text{KB}$ RAM at $M = 14$: 417 Gram-matrix entries plus 94 vector entries for $g$ and $w$), independent of horizon $T$. Note that dividing by $b_s$ twice in Step 7 normalizes spend error $(c_t - b)/b_s$ while scaling $\eta$ into inverse-dollar units. Disabling calibration ($\hat{\delta}_{t,m} \equiv 0$) reproduces each base pacer numerically identically ($\max|\Delta| \le 2.22 \times 10^{-16}$), isolating calibration's exact causal effect.

---

## 5. Experimental Design, Benchmarks, and Statistical Protocol

### Benchmarks and Anti-Leakage Verification

We evaluate across four public benchmarks verified by SHA-256 cryptographic checksums, totaling **40,785 paired method-runs across 4,755 unique routing streams** (24,025 multi-split and prospective method-runs across 3,395 streams, plus 16,760 post-pilot retrospective LODO, shock, and control method-runs across 1,360 streams; zero missing values, plus 3,540 diagnostic sensitivity method-runs in Appendix B):

- **SPROUT-o3mini [5]:** 43,012 deduplicated prompts across 14 LLMs ($119.0\times$ cost span) and 6 domains, with per-model input/output token counts matching official tariffs identically.
- **RouterBench (RB, 0-shot and 5-shot) [1]:** 36,481 clean 0-shot and 36,469 clean 5-shot prompts across 11 LLMs ($72.0\times$ span), including 26,802 deduplicated aligned pairs whose 0-to-5-shot cost ratio is $4.87\times\text{–}4.94\times$ ($1.43\%$ inter-model dispersion).
- **FusionBench (Later-Acquired External Validation, Same Pipeline, Not Blind) [35]:** 6,286 complete prompts across 20 open-weight LLMs (all 20 with complete score, cost, and input/output token logs) and 14 domains, evaluated strictly under frozen defaults locked before running any FusionBench experiment. Exact hash and 200-character prefix checks verify **0/6,286** prompt overlap with SPROUT or RouterBench. Seven of the 14 total domains and 5 of 8 LODO folds (`trivia_qa`, `squad`, `openbook_qa`, `commonsense_qa`, `boolq`, plus zero-overlap competition `math`, graduate-science `gpqa` [Graduate-Level Google-Proof Q&A], and `mbpp`) are strictly unseen by name.
- **AutoBench-2026-10 (CC-BY-4.0):** 201 joined raw-text prompts across 20 frontier October-2026 LLMs ($352.5\times$ cost span), serving as a small-$N$ heavy-tailed reasoning stress test.

Every fold verifies zero prompt-hash intersection across training (60%), validation (20%, used strictly to initialize $\lambda_0$), ID test (20%), and held-out OOD test splits. All featurizers, predictors (linear Ridge and Histogram-based Gradient-Boosted Regression [`HistGBR`]), and Duan smearing bias corrections—which adjust exponentiated log-cost predictions for retransformation bias—are fit strictly on training prompts. Per-query budgets are parameterized by normalized budget fraction $b_{\mathrm{frac}} = (b - c_{\min})/(c_{\max} - c_{\min})$ (typically $b_{\mathrm{frac}} \in \{0.15, 0.20, 0.35\}$, swept across 7 values for Pareto frontiers).

### Four Semantically Structured Studies and Baselines

We organize all experiments into four semantic studies:

1. **Study 1 — Cross-Domain Shift (LODO):** Evaluates 10 SPROUT+RouterBench domains, zero-overlap internal holdouts (including 7 unseen-split domains), and later-acquired external (same-pipeline, not blind) FusionBench (8 domains). We compare interleaved mixed streams against contiguous OOD bursts under Ridge and `HistGBR` backbones ($T = 1{,}200\text{–}1{,}500$).
2. **Study 2 — Provider Tariff Drift & Price Shocks:** Tests unannounced $3\times$/$5\times$ hikes, $1\times\text{In}/5\times\text{Out}$ asymmetric hikes, $0.3\times$ cuts, gradual drift, and multi-provider revisions. Evaluations span SPROUT token tables, SPROUT+RouterBench bill drift ($n = 5$ unique target models), and later-acquired external (same-pipeline, not blind) FusionBench shocks ($n = 4$ unique target models).
3. **Study 3 — Controls, Ablations & Long-Horizon Stability:** Runs Pure-ID ($\pi_{\mathrm{OOD}} = 0$) and RouterBench $0\to 5$-shot controls (Observation 1), negative ablations (`OOD-Prior-Shrink` [31], `Hull-Pruned-PD`, `Naive-Greedy-Label-PD`), and step-size $\eta$ sweeps (Proposition 3). It also measures matched-spend Pareto frontiers, single-threaded CPU latency, and full-rank $T = 5{,}000\text{–}6{,}000$ `Unbounded-RLS` and Joseph-form stabilized RLS stress tests (Proposition 4).
4. **Study 4 — Frontier Reasoning Stress Test & Budget Tail Overruns:** Evaluates contextual AutoBench-2026-10 under both primary runs and strict disjoint 50/15/35 train/val/test splits, alongside worst-case $\mathrm{Spend}/B$ tail quantiles and exploratory tail-guard mitigation across all studies (Proposition 5).

Alongside static and oracle bounds (`Cheapest`, `Strongest`, `Static-λ`, `Oracle-Cost PD`, `Offline-LP Oracle`) and three scalar pacers (`PD-Base`, `EMA-Pacer`, `Pathwise-Pacer`), we benchmark `EWMA-PM`, `BiCaR-Shared`, `BiCaR-Hier`, and three lightweight baselines: `RunningAvg-PM` (undecayed cumulative per-model log-ratio average), `Receipt-Scalar` (single token-receipt markup factor), and `Receipt-IO` (2-parameter input- and output-token dollar-rate tracker).

### Clustered Inference and Multiplicity Control

Streams sampled from the same held-out domain or shock model share prompts and shift structure, creating high intra-cluster correlation ($\mathrm{ICC}_1 = 0.146\text{–}0.239$, design effect $\mathrm{DEFF} = 5.0\text{–}15.6$ in Study 1 and $4.0\text{–}5.0$ in Study 2, shrinking effective sample size $4\times\text{–}15\times$). Treating nested streams as independent would severely overstate precision. We therefore average within each independent cluster first ($n = 10$ SPROUT+RouterBench domains, $n = 8$ FusionBench domains, and $n = 5$ or $4$ shock models). We then compute exact two-sided Wilcoxon signed-rank [34] and sign-flip permutation $p$-values with 10,000-draw cluster bootstrap 95% confidence intervals (CIs), applying Holm–Bonferroni correction within disjoint hypothesis families.

---

## 6. Empirical Results, Root-Cause Mechanics, and Regime Boundaries

### 6.1 Static Collapse, Uniform-Shift Invariance, and Falsified Baselines (Study 3 & Retrospective LODO)

Table 3 summarizes single-split retrospective LODO (900 streams) and Observation 1 controls (180 streams). Under cross-domain LODO shifts, `Static-λ` exhausts budgets early and falls back to the cheapest model on $27.2\%$ of SPROUT and $31.0\%$ of RouterBench queries ($77.0\%$ on MBPP). It trails adaptive `PD-Base` on **8 of 10 domains** (exact clustered Wilcoxon $p = 0.0098$; $-4.28\,\text{pp}$ on SPROUT and $-9.52\,\text{pp}$ on RouterBench, edging `PD-Base` slightly only on `MuSR` [$+0.07\,\text{pp}$] and `Chinese-Eval` [$+0.45\,\text{pp}$] where $\rho < 1$ prevents exhaustion). Even adaptive `PD-Base` leaves a consistent deficit below `Oracle-Cost PD` ($+1.40\,\text{pp}$ on SPROUT, $+0.45\,\text{pp}$ on RouterBench; $10/10$ domains, $p = 0.0020$). Across `EMA-Pacer` and `Pathwise-Pacer`, calibration rankings mirror `PD-Base` (`BiCaR-Hier` improves `Pathwise-Pacer` $+0.15\,\text{pp}$ on SPROUT and $+0.06\,\text{pp}$ on RouterBench, and matches or improves `EMA-Pacer`). Figure 2 illustrates the mechanism: on interleaved MBPP prompts, unpriced $6\times$ code bills drive `PD-Base`'s $\lambda_t$ upward and starve ID queries (Proposition 2), whereas billing calibration stabilizes $\lambda_t$ and tracks `Oracle-Cost PD`.

On the uniform $4.87\times\text{–}4.94\times$ RouterBench $0\to 5$-shot control (Observation 1), `Static-λ` collapses into $34.1\%\text{–}40.6\%$ fallback. By contrast, `PD-Base` ($0.8302$), `BiCaR-Hier` ($0.8305$), and `Oracle-Cost PD` ($0.8303$) coincide when the 5-shot wrapper is visible (cutting log-cost mean absolute error [MAE] by $-69.9\%$, from $0.1091$ to $0.0328$), and remain within $-0.28\,\text{pp}$ when hidden. On Pure-ID controls ($\pi_{\mathrm{OOD}} = 0$), calibration is safety-neutral ($+0.04$ to $+0.07\,\text{pp}$).

Three intuitively appealing baselines degrade sharply. `OOD-Prior-Shrink` (shrinking OOD quality toward flat priors via $k$-nearest-neighbor [$k$-NN] distance [31]) loses up to $-12.09\,\text{pp}$ on Chinese-Eval by erasing intact cross-domain rankings. `Hull-Pruned-PD` (removing models below the global average convex hull) loses up to $-13.55\,\text{pp}$ by discarding query-specific specialists. Finally, `Naive-Greedy-Label-PD` (updating quality bias greedily without exploration) trails label-free `PD-Base` on both benchmarks ($-3.24\,\text{pp}$ on Chinese-Eval) from self-reinforcing arm lockout (where early unlucky estimates permanently exclude strong arms).

| Evaluation Regime & Method | Quality | ID Quality | $\mathrm{Spend}/B$ | Fallback % | Key Diagnostic |
|---|---:|---:|---:|---:|---|
| **SPROUT Single-Split LODO (450 streams, 14 LLMs)** | | | | | |
| `Static-λ` | 0.7532 | 0.7956 | 0.978 | 27.2% | Early budget collapse |
| `PD-Base` (uncalibrated scalar pacer) | 0.7960 | 0.8568 | 0.992 | 0.1% | Leaves $+1.40\,\text{pp}$ oracle gap |
| `BiCaR-Shared + PD` | **0.7982** | **0.8585** | 0.993 | 0.1% | Leads pooled linear LODO |
| `BiCaR-Hier + PD` | 0.7977 | 0.8578 | 0.995 | 0.1% | Slight variance drag vs. Shared |
| `Naive-Greedy-Label-PD` (negative control) | 0.7953 | 0.8442 | 0.982 | 0.1% | Trails label-free `PD-Base` |
| `Oracle-Cost PD` / `Offline-LP Oracle` | 0.8100 / 0.9827 | 0.8665 / — | 0.990 / 0.599† | 0.0% | Cost-oracle / exact LP (900/900 feasible) |
| **RouterBench Single-Split LODO (450 streams, 11 LLMs)** | | | | | |
| `Static-λ` | 0.5729 | 0.6001 | 0.957 | 31.0% | $77.0\%$ fallback on MBPP |
| `PD-Base` | 0.6681 | 0.7390 | 0.988 | 0.1% | Leaves $+0.45\,\text{pp}$ oracle gap |
| `BiCaR-Shared + PD` | **0.6697** | **0.7421** | 0.989 | 0.1% | Recovers ID starvation |
| `BiCaR-Hier + PD` | 0.6691 | **0.7421** | 0.989 | 0.0% | Matches Shared on ID slice |
| `Oracle-Cost PD` / `Offline-LP Oracle` | 0.6726 / 0.8793 | 0.7457 / — | 0.987 / 0.509† | 0.0% | †Measured min-cost optimal spend (2026-12-09; legacy printed 1.000 / 0.822) |
| **Observation 1 Controls (180 streams)** | | | | | |
| Pure-ID SPROUT (`PD-Base` / `BiCaR-Hier`) | 0.8666 / 0.8674 | — | 0.975 / 0.981 | 0.0% / 0.1% | $+0.07\,\text{pp}$ safety-neutral |
| Pure-ID RouterBench (`PD-Base` / `BiCaR-Hier`) | 0.7598 / 0.7602 | — | 0.979 / 0.980 | 0.0% / 0.0% | $+0.04\,\text{pp}$ safety-neutral |
| Uniform $0\to 5$-shot Visible (`Static` / `PD` / `BiCaR` / `Oracle`) | 0.6929 / 0.8302 / 0.8305 / 0.8303 | — | 0.873–1.001 | 34.1% (Static) | Confirms Obs. 1 ($-69.9\%$ MAE) |

*Table 3: Single-split retrospective LODO (900 streams) and Observation 1 controls (180 streams) across SPROUT and RouterBench; multi-split and later-acquired external (same-pipeline, not blind) inference appear in Table 4.*

![Figure 2: Online trajectories illustrating heterogeneous blindness and recovery. (a–b) RouterBench MBPP interleaved shadow price and cumulative ID quality: PD-Base inflates lambda_t to offset 6x underpriced code bills and starves ID queries, while billing calibration tracks Oracle-Cost PD. (c–d) SPROUT mid-stream 5x gpt-4o-mini tariff hike: shocked-arm routing share and post-shock quality show receipt calibration diverting traffic label-free.](../results/figures/fig2_online_trajectories.png)

### 6.2 Cross-Domain Shift and Blind External Validation (Study 1)

Table 4 consolidates clustered Holm–Bonferroni inference across later-acquired external (same-pipeline, not blind) FusionBench (960 streams), multi-split SPROUT+RouterBench LODO (1,080 streams across 3 splits), and zero-overlap internal holdouts (400 streams), visualized in Figure 3 and Figure 7a. Three results stand out:

1. **Universal Log-Cost Calibration Accuracy (On-Policy and Unconfounded Common-Support):** Contextual calibration reduces post-warmup log-cost MAE with family-wise Holm significance across all four domain families: $-0.161$ on SPROUT+RB Ridge ($10/10, p_{\mathrm{Holm}} = 0.0156$), $-0.081$ on HistGBR ($9/10, p_{\mathrm{Holm}} = 0.0234$), $-0.088$ on later-acquired FusionBench Ridge ($8/8, p_{\mathrm{Holm}} = 0.0312$), and $-0.037$ on FusionBench HistGBR ($7/8, p_{\mathrm{Holm}} = 0.0469$). Unconfounded common-support evaluation across *all $M$ arms* confirms this is not an on-policy selection artifact: on SPROUT+RB Ridge, `BiCaR-Hier` ($0.3317$) and `BiCaR-Shared` ($0.3326$) beat both raw `PD-Base` ($0.4536$, $10/10, p = 0.0020$) and `EWMA-PM` ($0.4663$, $9/10, p = 0.0098$; `EWMA-PM` degrades unvisited arms), and beat `EWMA-PM` on $7/8$ FusionBench HistGBR domains ($p = 0.0234$). Across the 10 interleaved SPROUT+RB domains, MAE reduction tracks accuracy gain tightly (Pearson $r = 0.893$, Spearman $r_S = 0.952$; pooling contiguous bursts drops $r_S$ to $0.358$, validating Theorem 1's mixing scope).
2. **Holm-Significant Blind External Gains and Absolute Accuracy Dominance Under Fast Linear Backbones:** On later-acquired (same-pipeline, not blind) FusionBench with linear Ridge ($n = 8$ domains), two calibrators reach family-wise significance: `EWMA-PM` gains $+0.371\,\text{pp}$ ($8/8, p_{\mathrm{Holm}} = 0.0469$, absolute accuracy $0.6462$) and `BiCaR-Shared` gains $+0.299\,\text{pp}$ mixed ($0.6455$) and $+0.223\,\text{pp}$ pooled ($0.6437$, both $8/8, p_{\mathrm{Holm}} = 0.0469$). Both survive leave-one- and leave-two-domains-out checks ($p \le 0.0312$), and on the **5 strictly unseen-by-name FusionBench domains**, `BiCaR-Shared + Ridge` wins **5/5** both mixed ($+0.245\,\text{pp}$) and pooled ($+0.182\,\text{pp}$, exact floor $p = 0.0625 = 2^{-(5-1)}$). (Pooling all 42 exploratory + confirmatory LODO tests globally sets global $p_{\mathrm{Holm}} = 0.328$ / Benjamini–Hochberg $q = 0.109$, whereas pre-specified disjoint family inference is $p_{\mathrm{Holm}} = 0.0469$.) On zero-overlap SPROUT+RB holdouts, `BiCaR-Shared` gains $+0.323\,\text{pp}$ ($8/10$, uncorrected $p = 0.0137$, $p_{\mathrm{Holm}} = 0.1641$) and $+0.414\,\text{pp}$ across the 7 unseen-split domains ($6/7$, uncorrected $p = 0.0469$, $p_{\mathrm{Holm}} = 0.5156$), while `EWMA-PM` stays near zero ($+0.039$ and $-0.045\,\text{pp}$).
3. **Complete Attenuation Under Nonlinear Trees and Negative Burst-Transition Crossover:** Upgrading to nonlinear `HistGBR` on later-acquired FusionBench collapses all calibrators—and `Oracle-Cost PD` ($+0.195\,\text{pp}, p = 0.25$)—to statistical null ($p_{\mathrm{Holm}} = 1.0000$). For backbone selection, `Ridge` also achieves **higher absolute LODO accuracy** than `HistGBR` on both corpora: `Ridge + BiCaR-Shared` reaches $0.6455$ vs. `HistGBR + PD-Base` $0.6244$ ($+2.10\,\text{pp}$) on later-acquired FusionBench mixed, and $0.7303$ vs. $0.7208$ ($+0.95\,\text{pp}$) on SPROUT+RB mixed (even `Static-λ` drops from $0.7101$ [$8.7\%$ fallback] on SPROUT+RB HistGBR to $0.6764$ [$23.7\%$ fallback] on Ridge). On SPROUT+RB HistGBR, $80\%$ of contextual gains stem from one domain (`Chinese-Eval`; dropping it cuts `BiCaR-Shared` to $+0.057\,\text{pp}$ and flips `BiCaR-Hier` to $-0.048\,\text{pp}$). On a RouterBench MBPP burst-length sweep ($\eta = 0.02, 1/\eta = 50$), gains cross zero right at $L = 50$ ($+1.56\,\text{pp}$ at $L=1 \to +0.25$ at $L=10 \to -0.31$ at $L=50 \to -0.78\,\text{pp}$ at $L=600$). Beyond $L \gtrsim 1/\eta$, scalar $\lambda_t$ already absorbs the block shift, so online cost calibration adds redundant dual–calibrator double-counting at block boundaries and finite-sample variance.

| Hypothesis Family & Evaluation Slice | Cluster Unit ($p_{\min}$) | Mean $\Delta$ | Wins | Exact Wilc. $p$ | Family $p_{\mathrm{Holm}}$ | Cluster 95% CI |
|---|---|---:|:---:|---:|---:|---|
| **Blind External FusionBench LODO (Mixed)** | | | | | | |
| Ridge: `EWMA-PM` vs. `PD-Base` (Abs: 0.6462 vs. 0.6425) | $n=8$ domains (0.0078) | **+0.371 pp** | 8/8 | 0.0078 | **0.0469** | [+0.146, +0.728] |
| Ridge: `BiCaR-Shared` vs. `PD-Base` (Abs: 0.6455) | $n=8$ domains (0.0078) | **+0.299 pp** | 8/8 | 0.0078 | **0.0469** | [+0.180, +0.437] |
| Ridge: `BiCaR-Hier` vs. `PD-Base` (Abs: 0.6452) | $n=8$ domains (0.0078) | +0.276 pp | 7/8 | 0.0156 | 0.0625 | [+0.125, +0.464] |
| HistGBR: `EWMA-PM` / `Shared` / `Hier` vs. `PD` (Abs: ~0.625) | $n=8$ domains (0.0078) | +0.098 / -0.027 / +0.058 pp | 3–4/8 | $\ge 0.578$ | 1.0000 | Spans zero |
| **Blind External FusionBench LODO (Pooled: Mixed + Bursts)** | | | | | | |
| Ridge: `BiCaR-Shared` vs. `PD-Base` (Abs: 0.6437 vs. 0.6414) | $n=8$ domains (0.0078) | **+0.223 pp** | 8/8 | 0.0078 | **0.0469** | [+0.123, +0.333] |
| Ridge: `EWMA-PM` / `BiCaR-Hier` vs. `PD-Base` | $n=8$ domains (0.0078) | +0.290 / +0.328 pp | 6/8 / 7/8 | 0.250 / 0.023 | 1.000 / 0.117 | [-0.059,+0.802] / [+0.088,+0.690] |
| **Internal Multi-Split LODO & Holdouts (Ridge)** | | | | | | |
| SPROUT+RB Pooled: `BiCaR-Shared` vs. `PD` (0.7311 vs. 0.7288) | $n=10$ domains (0.0020) | +0.225 pp | 7/10 | 0.0273 | 0.1641 | [+0.081, +0.379] |
| Zero-Overlap Holdouts (All 10): `BiCaR-Shared` vs. `PD` | $n=10$ domains (0.0020) | +0.323 pp | 8/10 | 0.0137 | 0.1641 | [+0.120, +0.554] |
| Unseen-Split Holdouts (7): `BiCaR-Shared` vs. `PD` | $n=7$ domains (0.0156) | +0.414 pp | 6/7 | 0.0469 | 0.5156 | [+0.152, +0.708] |
| **Head-to-Head Complexity (`BiCaR-Hier` minus `EWMA-PM`)** | | | | | | |
| Later-acquired FusionBench Ridge Mixed | $n=8$ domains (0.0078) | -0.095 pp | 2/8 | 0.4609 | 1.0000 | [-0.296, +0.066] |
| SPROUT+RB Bill Drift Shocks | $n=5$ models (0.0625) | **-0.193 pp** | **0/5** | 0.0625 | 0.3750 | [-0.248, -0.143] |
| Later-acquired FusionBench Shocks (OLS-aligned: -0.042 pp) | $n=4$ models (0.1250) | -0.034 pp | 1/4 | 0.3750 | 1.0000 | [-0.090, +0.035] |
| Pooled Unique Shock Models *(Exploratory Uncorrected)* | $n=9$ models (0.0039) | **-0.123 pp** | **1/9** | **0.0117** | *Exploratory* | [-0.188, -0.054] |
| **Log-Cost Calibration MAE (`BiCaR-Hier` vs. Raw `PD-Base`)** | | | | | | |
| SPROUT+RB Ridge / HistGBR | $n=10$ domains (0.0020) | **-0.161 / -0.081** | 10/10 / 9/10 | 0.0020 / 0.0039 | **0.0156 / 0.0234** | [-0.287,-0.061] / [-0.149,-0.031] |
| Later-acquired FusionBench Ridge / HistGBR | $n=8$ domains (0.0078) | **-0.088 / -0.037** | 8/8 / 7/8 | 0.0078 / 0.0156 | **0.0312 / 0.0469** | [-0.154,-0.039] / [-0.058,-0.017] |

*Table 4: Clustered Holm–Bonferroni inference across later-acquired external (same-pipeline, not blind) validation, internal LODO/holdouts, head-to-head complexity comparisons, and log-cost MAE calibration. Here $p_{\min} = 2^{-(n-1)}$ is the smallest two-sided exact Wilcoxon $p$-value achievable with $n$ clusters; OLS denotes Ordinary Least Squares tariff alignment (Appendix B). Non-significant HistGBR slices reflect no demonstrated gain at $n = 8$, not proof of exact zero effect.*

![Figure 3: Strictly later-acquired external (same-pipeline, not blind) FusionBench validation (20 LLMs, zero prompt overlap). (a) Under linear Ridge, both EWMA-PM (+0.371 pp) and BiCaR-Shared (+0.299 pp) achieve 8/8 Holm-significant gains across all eight domains (including 5/5 strictly unseen-by-name domains). (b) Prospective tariff shocks across four target models.](../paper/figures/fig_fb_lodo_clean.png)

### 6.3 Provider Tariff Shocks and Why Simpler Per-Model EWMA Beats Hierarchical Calibration (Study 2)

Head-to-head accuracy comparisons consistently favor simpler `EWMA-PM` over coupled `BiCaR-Hier` under isolated provider tariff shifts (Table 4 and Figure 4). On SPROUT+RouterBench multi-split bill drift, `EWMA-PM` beats `BiCaR-Hier` on all **5 of 5** unique target models ($+0.781\,\text{pp}$ vs. $+0.588\,\text{pp}$ over `PD-Base`; $-0.193\,\text{pp}$ deficit, confirmatory $n = 5$ $p_{\mathrm{Holm}} = 0.3750$; secondary $n = 15$ shock-cell uncorrected $p = 0.0125$). On SPROUT token-table shocks, `EWMA-PM` again leads by $+0.075\,\text{pp}$. On later-acquired FusionBench shocks, `EWMA-PM` beats `BiCaR-Hier` on 3 of 4 models ($+0.237\,\text{pp}$ vs. $+0.202\,\text{pp}$, $-0.034\,\text{pp}$ gap, $p_{\mathrm{Holm}} = 1.0000$). Aligning a stale `deepseek-r1` metadata column via train-only Ordinary Least Squares (OLS; Appendix B) widens this gap to $-0.042\,\text{pp}$. Because an exact two-sided Wilcoxon test has minimum floor $p_{\min} = 2^{-(n-1)}$ ($0.0625$ at $n = 5$ and $0.125$ at $n = 4$), neither shock corpus can individually cross $\alpha = 0.05$ even with unanimous wins. Exploratory pooling across all $n = 9$ unique shock models ($p_{\min} = 0.0039$) confirms `EWMA-PM`'s directional advantage (**8 of 9 models**, $-0.123\,\text{pp}$, exploratory uncorrected Wilcoxon $p = 0.0117$; **8 of 8** excluding `deepseek-r1`, $p = 0.0078$). Because `BiCaR-Hier` fails to beat `EWMA-PM` on all six head-to-head complexity gates (Table 4), our pre-specified parsimony criterion rejects `BiCaR-Hier` as a default calibrator.

![Figure 4: Simple and token-receipt baselines across provider tariff drift. (a) SPROUT token-table shocks show EWMA-PM leading isolated hikes, whereas all passive zero-exploration calibrators lose to PD-Base under simultaneous multi-provider price cuts. (b) Multi-split bill drift shows EWMA-PM leading across all three drift regimes (beating BiCaR-Hier on 5/5 unique target models).](../results/figures/fig9_simple_baselines_price_drift.png)

#### Exact Analytical Root Cause of Hierarchical Failure

Why does `BiCaR-Hier` trail a 2-scalar EWMA on tariff shocks despite strictly lower log-cost MAE? First-principles analysis exposes three compounding mechanisms (Figure 5a):

1. **Slower Warm-Start Forgetting ($3.2\times\text{–}3.7\times$ Early Separation; $3.4\times$ Half-Life):** After $k$ post-shock visits to a shocked model, an uncoupled estimator's step response is $f(k; \gamma, \mu) = (1 - \gamma^k)/(1 + (1-\gamma)\mu)$. `EWMA-PM` ($\gamma_{\mathrm{pm}}=0.95, \mu_{\mathrm{pm}}=2.0$) cuts stale history in half every $13.5$ visits, whereas `BiCaR-Hier`'s per-model block ($\gamma_m=0.985, \mu_m=15.0$) has a $45.9$-visit half-life ($3.40\times$ slower) and $7.5\times$ stronger ridge shrinkage. On a $5\times$ jump ($\Delta = \ln 5 = 1.609$ nats), `EWMA-PM` separates the shocked arm **$3.74\times$ faster at $k = 1$ visit** ($0.073$ vs. $0.020$ nats; uncoupled ratio $3.71\times$) and **$3.20\times$ faster at $k = 10$ visits** ($0.587$ vs. $0.183$ nats).
2. **Permanent Alternating Gauss–Seidel Intercept Spillover:** Because both $w_{\mathrm{sh}}$ and $w_m$ include an intercept, alternating updates cannot separate a single-model hike from a global shift (classic additive backfitting collinearity [40, 39]). In the intercept-only mean-field steady state under positive visit shares ($\nu_1$ on shocked model 1 with shift $|\Delta| < B_z$, and $1 - \nu_1$ on unshocked arms with zero-mean covariates), the steady-state Gram diagonals satisfy $A_{\mathrm{sh}} \to (1 - \gamma_{\mathrm{sh}})^{-1}$ and $A_m \to (1 - \gamma_m)^{-1}$. Setting shrinkage products $\kappa_{\mathrm{sh}} = (1-\gamma_{\mathrm{sh}})\mu_{\mathrm{sh}} = 0.24$ and $\kappa_m = (1-\gamma_m)\mu_m = 0.225$, the fixed-point system (Equation 8)
   $$w_{\mathrm{sh}}^* = \frac{\nu_1(\Delta - w_1^*) - (1-\nu_1)w_{\mathrm{other}}^*}{1 + \kappa_{\mathrm{sh}}}, \qquad w_1^* = \frac{\Delta - w_{\mathrm{sh}}^*}{1 + \kappa_m}, \qquad w_{\mathrm{other}}^* = \frac{-w_{\mathrm{sh}}^*}{1 + \kappa_m} \tag{8}$$
   eliminates $w_1^*$ and $w_{\mathrm{other}}^*$ cleanly to yield exact permanent shared-intercept spillover (Equation 9):
   $$w_{\mathrm{sh}}^* = \frac{\kappa_m}{(1 + \kappa_{\mathrm{sh}})(1 + \kappa_m) - 1}\,\nu_1\Delta = \frac{0.225}{1.24 \times 1.225 - 1}\,\nu_1\Delta = \frac{75}{173}\,\nu_1\Delta \approx 0.4335\,\nu_1\Delta. \tag{9}$$
   Concretely, for a $5\times$ hike ($\Delta = 1.609$), Equation (9) gives a permanent spillover of $+0.174$ nats ($+19.1\%$) at $\nu_1 = 0.25$ and $+0.349$ nats ($+41.7\%$) in Figure 5a's alternating two-arm trace ($\nu_1 = 0.50$). After 30 shocked visits in Figure 5a ($\nu_1 = 0.50$), the leaked shared intercept reaches $+0.212$ nats—falsely inflating *every unshocked model's* predicted cost by $e^{0.212} - 1 \approx +23.6\%$ and slowing substitution away from the overpriced arm. Live closed-loop routing on a $5\times$ `gpt-4o-mini` shock confirms this behavior directly: `BiCaR-Hier`'s peak shared spillover $|\psi_t^\top w_{\mathrm{sh}}|$ hits $0.793$ nats post-shock (post-shock quality $0.8473$), whereas `EWMA-PM` achieves $0.8521$ with unshocked arms staying near $0.201$ nats mean $|\hat{\delta}_{t,m}|$.
3. **Wall-Clock Versus Event-Time Decay Asymmetry:** Shared matrix $A_{\mathrm{sh}}$ decays on every query (*wall-clock time*), whereas each model matrix $A_m$ decays only when model $m$ is called (*event time*). At $10\%$ traffic share, $A_{\mathrm{sh}}$ forgets half of pre-shock history in $86.3$ global queries while $A_m$ requires $459$ global queries, letting $w_{\mathrm{sh}}$ react first and trap the shock.

*Causal Ablation Proving an Irreducible Trade-Off.* To verify causality, we ran an exploratory retrospective ablation on SPROUT+RouterBench removing the shared intercept from $w_{\mathrm{sh}}$ and matching `EWMA-PM`'s per-model speed (strictly excluded from later-acquired FusionBench and AutoBench). That decoupled variant removes $100\%$ of `BiCaR-Hier`'s shock deficit ($+1.084\,\text{pp}$ vs. $+1.056\,\text{pp}$ `EWMA-PM` and $+0.824\,\text{pp}$ `BiCaR-Hier`), yet drops `Chinese-Eval` LODO accuracy from $+0.511\,\text{pp}$ (`BiCaR-Shared`) to $+0.018\,\text{pp}$ because fast per-model intercepts noisily absorb shared prompt shifts. `EWMA-PM` versus `BiCaR-Shared` thus reflects an irreducible bias–variance trade-off rather than a hyperparameter oversight.

![Figure 5: First-principles root causes of regime specialization. (a) Warm-start 5x tariff shock (alternating two-arm trace, nu_1 = 0.50) showing EWMA-PM's 3.74x (k=1) and 3.20x (k=10) faster separation and BiCaR-Hier's +0.212 nat (+23.6%) shared-intercept spillover at k=30. (b) Two-way ANOVA log-billing residual variance shares explaining why shared contextual calibration leads on RouterBench Ridge (79.4% shared %Q) while FusionBench HistGBR raises irreducible interaction %E to 62.4%.](../paper/figures/fig_root_cause_clean.png)

### 6.4 Two-Way ANOVA Regime Map, Matched-Spend Pareto, and End-to-End Latency

To explain *when* shared calibration beats per-model smoothing on domain shifts, we run 2-way ANOVA on held-out log-billing residual matrices $\delta_{i,m} = \ln(c_{i,m}/\hat{c}_{i,m})$. This splits variance into three orthogonal shares: shared prompt shift (`%Q`, captured by `BiCaR-Shared`), per-model offset (`%M`, captured by `EWMA-PM`), and interaction (`%E`, largely latent CoT length). Table 5 and Figure 5b match empirical winners cleanly:

- On **RouterBench Ridge**, shared prompt structure dominates ($79.4\%$ `%Q` vs. $2.1\%$ `%M`), so contextual calibration outperforms per-model smoothing across 7-budget matched-spend Pareto frontiers on MBPP (`BiCaR-Shared` $+1.722\,\text{pp}$ and `BiCaR-Hier` $+1.936\,\text{pp}$ vs. `EWMA-PM` $+0.079\,\text{pp}$, yielding $+1.64\,\text{pp}$ and $+1.86\,\text{pp}$ Pareto gaps over `EWMA-PM` [single held-out-domain cell: RouterBench Ridge, MBPP; across all 4 matched-spend Pareto scenarios BiCaR-Shared − EWMA-PM is mean −0.25 pp / median −0.51 pp (2/4 positive); across 20 Suite-1 dataset×backbone×domain cells mean +0.23 pp / median +0.19 pp (16/20 positive)]). Conversely, on the tariff-shock Pareto frontier (`SPROUT 5x gpt-4o-mini`, Figure 6a), `EWMA-PM` ($+1.243\,\text{pp}$) leads `BiCaR-Hier` ($+1.173\,\text{pp}$) and `BiCaR-Shared` ($+0.146\,\text{pp}$).
- On **FusionBench**, total residual variance is already less than half that of RouterBench/SPROUT under identical Ridge ($0.188$ vs. $0.391\text{–}0.419$). Upgrading from Ridge to nonlinear `HistGBR` trims total variance further ($0.188 \to 0.177$, $-5.7\%$) while absorbing residual shared curvature (`%Q` falls from $39.6\%$ to $33.3\%$, raising `%E` to $62.4\%$), collapsing all calibrators to null. On `FusionBench:mbpp (HistGBR)`, models shift in opposite signs ($0.46\times$ to $1.06\times$); averaging across models hurts `BiCaR-Shared` ($-0.177\,\text{pp}$) while per-model tracking helps `EWMA-PM` ($+1.330\,\text{pp}$, though dropping `mbpp` flips `EWMA-PM` to $-0.078\,\text{pp}$).

Table 6 quantifies the sharp systems trade-off on a single Apple M1 CPU thread (Figure 6b). Online calibrator steps take just $0.045\text{–}0.102\,\text{ms/query}$. End-to-end single-query latency (featurizer + predictors + calibrator) is **$1.68\text{–}1.73\,\text{ms/query}$** for `Ridge` versus **$19.84\,\text{ms/query}$** for `HistGBR`—an **$11.4\times\text{–}11.8\times$ speedup**—while `Ridge + BiCaR-Shared/EWMA-PM` simultaneously beats `HistGBR` by $+0.95$ to $+2.18\,\text{pp}$ in absolute LODO accuracy. Paired spend-quality audits also rule out spend confounding across every main suite: Spearman $r_S(\Delta Q, \Delta \mathrm{Spend}/B)$ is non-significant on SPROUT+RB LODO ($+0.048$ to $+0.059$) and later-acquired FusionBench ($-0.011$ to $-0.015$), and negative on multi-split bill drift ($-0.215, p = 0.0012$, meaning accuracy gains occur at slightly *lower* spend).

| Benchmark & Backbone | Total Var. | Shared `%Q` | Model `%M` | Inter. `%E` | Empirical Accuracy Winner |
|---|---:|---:|---:|---:|---|
| RouterBench (`Ridge`) | 0.3905 | **79.4%** | 2.1% | 18.5% | `BiCaR-Shared` / `BiCaR-Hier` (MBPP Pareto $+1.64$ / $+1.86\,\text{pp}$ vs. `EWMA-PM`; one domain only, 4-scenario mean $-0.25$ pp) |
| SPROUT (`Ridge`) | 0.4194 | 47.2% | 6.8% | 46.0% | `BiCaR-Shared` (prompt shift) / `EWMA-PM` (tariff drift) |
| FusionBench (`Ridge`) | 0.1877 | 39.6% | 4.6% | 55.8% | Both Holm-sig. (`EWMA-PM` $+0.37\,\text{pp}$; `Shared` $+0.30\,\text{pp}$) |
| FusionBench (`HistGBR`) | **0.1770** | **33.3%** | 4.3% | **62.4%** | Statistical null for all calibrators & `Oracle-Cost PD` |

*Table 5: Two-way ANOVA log-billing residual variance decomposition across benchmarks and backbones.*

| Routing Configuration (Apple M1, 1 Thread) | Online Step (ms/query) | Featurizer (ms/query) | Backbone (ms/query) | End-to-End (ms/query) | Speed vs. `HistGBR` |
|---|---:|---:|---:|---:|---:|
| `PD-Base` (`Ridge`) | 0.022 | 1.539 | 0.093 | 1.653 | $12.0\times$ faster |
| `EWMA-PM` (`Ridge`) | **0.045** | 1.539 | 0.093 | **1.676** | **$11.8\times$ faster** |
| `BiCaR-Shared` (`Ridge`) | **0.063** | 1.539 | 0.093 | **1.694** | **$11.7\times$ faster** |
| `BiCaR-Hier` (`Ridge`, clipped / unclipped) | 0.102 / 0.075 | 1.539 | 0.093 | 1.733 | $11.4\times$ faster |
| `BiCaR-Hier` (`HistGBR`) | 0.102 | 1.539 | 18.197 | **19.837** | $1.0\times$ baseline |

*Table 6: Single-threaded Apple M1 CPU latency breakdown for the clean online inner loop (adding per-step research telemetry logging wraps `BiCaR-Hier` to $0.171\,\text{ms/query}$).*

![Figure 6: Matched-realized-spend Pareto frontier and single-threaded CPU latency. (a) Seven-budget Pareto curve on SPROUT 5x gpt-4o-mini showing EWMA-PM (+1.243 pp) leading BiCaR-Hier (+1.173 pp) at matched realized spend. (b) End-to-end single-query CPU latency showing linear Ridge plus lightweight calibration runs 11.4x–11.8x faster than HistGBR.](../results/figures/fig12_pareto_and_latency.png)

### 6.5 Long-Horizon Stability and Four Explicit Negative Boundaries (Studies 3 & 4)

*Full-Rank Long-Horizon RLS Collapse (Proposition 4 & Corollary 4.1).* Over short streams ($T = 1{,}500$), `Unbounded-RLS` masks instability behind output clipping while inflating weight norms $4.7\times\text{–}20.5\times$ ($\|w_{\mathrm{sh}}\|_2$ up to $8.99$ vs. $0.44$ for `BiCaR-Hier`). Extending real RouterBench streams (English prose followed by Chinese-Eval in 18 full-rank features) to $T = 5{,}000\text{–}6{,}000$ triggers Corollary 4.1 directly. As $\lambda_{\max}(P_{\mathrm{sh}})$ crosses $4.05 \times 10^{11}$–$1.25 \times 10^{15}$, Sherman–Morrison subtraction breaks float64 SPD ($\lambda_{\min} = -947$ at $t = 3{,}500$; $-4.58 \times 10^5$ at $t = 4{,}500$). Consequently, `Unbounded-RLS` OOD accuracy collapses by **$-2.45\,\text{pp}$ ($T=5{,}000$) to $-5.84\,\text{pp}$ ($T=6{,}000$) even with clipping** ($-13.78\,\text{pp}$ and 228 overflows unclipped; Figure 7b). Supplementary numerical diagnostics confirm this instability is mathematical rather than a naive Sherman–Morrison artifact: even classically stabilized **Joseph-form unregularized RLS** loses float64 SPD at $T = 6{,}000$ ($\lambda_{\min} = -354.4, \|w_{\mathrm{sh}}\|_2 = 76{,}656$), whereas Cholesky-regularized RLS ($0.3835$) and discounted ridge (`BiCaR-Hier`, $0.3847$, $\|w\|_2 \le 0.47$, $\lambda_{\min} \ge 30.0$) remain rock-solid with zero overflows.

![Figure 7: Multi-split LODO across Ridge vs. HistGBR backbones and long-horizon RLS failure. (a) Three-split mixed LODO averages across 10 SPROUT+RouterBench domains showing BiCaR-Shared leading under Ridge (leave-one-domain checks show 80% of HistGBR gains stem from Chinese-Eval). (b) Real RouterBench T=5,000–6,000 stress test proving Unbounded-RLS float64 SPD collapse (-2.45 to -13.78 pp) versus unconditionally bounded Discounted Ridge (0.0 pp loss reference).](../results/figures/fig11_hgb_multisplit_and_rls_t5000.png)

Four sharp empirical conditions bound where passive receipt-only calibration cannot improve accuracy (Figure 8):

1. **High-Capacity Nonlinear Backbones (Null Gain):** On later-acquired FusionBench, offline `HistGBR` already absorbs residual prompt-cost curvature. Neither online calibrators ($p_{\mathrm{Holm}} = 1.0000$) nor `Oracle-Cost PD` ($+0.195\,\text{pp}, p = 0.25$) show statistically detectable LODO accuracy gains at $n = 8$.
2. **Unannounced Price Cuts Without Exploration (Asymmetric Blindness):** Passive calibrators observe invoices only for selected models. When expensive frontier models receive sudden tariff cuts in SPROUT's multi-provider revision scenario (Figure 4a), passive routers never sample those unchosen arms. Every passive calibrator loses **$-0.08$ to $-0.71\,\text{pp}$** against `PD-Base` (`Receipt-Scalar` $-0.08\,\text{pp}$, `Receipt-IO`/`RunningAvg-PM` $-0.16$ to $-0.17\,\text{pp}$, `EWMA-PM` $-0.33\,\text{pp}$, `BiCaR-Hier` $-0.38\,\text{pp}$, `BiCaR-Shared` $-0.71\,\text{pp}$), while `Oracle-Cost PD` gains $+0.996\,\text{pp}$. Even when gateways maintain published per-token tariff tables, receipt calibration remains necessary to absorb unannounced edits, cached-token tiers, and silent backend verbosity shifts—so production systems should pair tariff webhooks with receipt tracking. (Meanwhile, `Receipt-IO` achieves clean SPROUT tails [$1.020\times$] partly because Duan smearing inflates predicted output tokens $1.37\times\text{–}1.89\times$.)
3. **Inverted Reasoning Cost–Quality Correlation (Study 4, AutoBench-2026-10):** Across 20 frontier October-2026 reasoning models on a disjoint 50/15/35 split, **19 of 20 show negative cost–correctness correlation**. Mean correlation is $r = -0.2085$, reaching $-0.3846$ on `Minimax-m3`, because unsolved prompts trigger long failed reasoning loops while correct answers terminate quickly. Online calibration therefore yields zero accuracy gain (`Ridge PD-Base` $0.9335$ vs. $0.9327\text{–}0.9331$; `HistGBR` $0.9286$ vs. $0.9260\text{–}0.9272$), mirroring our latent-CoT boundary on GPQA ($-0.27\,\text{pp}$) and competition MATH ($0.00\,\text{pp}$), where `o3-mini` averages 2,573 output tokens from 600-character prompts.
4. **Heavy-Tailed Single-Call Overruns (Proposition 5, Figure 8b):** Across all 40,785 method-runs, median $\mathrm{Spend}/B$ stays tightly within $0.95\text{–}1.00$. Yet single heavy-tailed reasoning traces still breach the soft reserve guard: $\max \mathrm{Spend}/B$ hits **$1.084\times$** on SPROUT token shocks ($\$0.137 = 9.9\%\,B$ `o3-mini` call), **$1.106\times$** on multi-split bill drift ($\$0.167 = 12.1\%\,B$), and **$1.686\times$** on primary AutoBench streams ($\$0.523 = 79.4\%\,B$ `Gpt-5.6-sol` trace; $1.39\times\text{–}1.66\times$ on the disjoint 50/15/35 split). Even `Oracle-Cost PD` reaches **$1.023\times$** ($1.026\times\text{–}1.032\times$ on disjoint splits) under the $1.15\times$ soft reserve margin. Adding an exploratory train-calibrated 99th-percentile cost guard (`train_p99_guard`) reduces AutoBench worst-case `Spend/B` from $1.532\times \to 1.033\times$ (Ridge, $0.0\% > 5\%$) and $1.686\times \to 1.132\times$ (HistGBR), while strict hard caps still require provider `max_tokens` limits.

![Figure 8: Regime-boundary synthesis and budget tail overruns. (a) Five-axis cluster mean gains confirm EWMA-PM leads tariff shocks while BiCaR-Shared leads unseen-split contextual holdouts and shares later-acquired Ridge gains. (b) Worst-case Spend/B across studies verifies Proposition 5: soft ex-ante reserve guards permit up to 1.11x–1.69x tail overruns under heavy-tailed reasoning calls.](../paper/figures/fig_regime_tails_clean.png)

---

## 7. Practitioner Deployment Guide, Limitations, and Conclusion

Table 7 distills our proofs and 40,785 method-runs into an operational decision guide answering RQ1–RQ4.

| Deployment Regime / Condition | Recommended Configuration | Verified Mechanism & Evidence | Mandatory Operational Guardrail |
|---|---|---|---|
| **Isolated API Tariff Hikes / Per-Model Drift** | **`EWMA-PM` + `PD-Base`** ($0.045\,\text{ms/query}$ step) | Beats `BiCaR-Hier` on 8/9 shock models (exploratory $p=0.012$); zero shared-intercept spillover; $3.2\times\text{–}3.7\times$ faster early tracking. | Add periodic $\epsilon_{\mathrm{exp}}$-exploration or tariff webhook for price *cuts*. |
| **Shared Prompt-Structure Shift + Low-Latency SLA** | **`BiCaR-Shared` + `Ridge`** ($1.69\,\text{ms/query}$ end-to-end) | Captures shared `%Q` shift ($79\%$ RB); Holm-sig. on later-acquired FusionBench ($8/8, p_{\mathrm{Holm}}=0.047$); $11.7\times$ faster & $+0.95\text{–}2.10\,\text{pp}$ higher accuracy than `HistGBR`. | Keep dual step size $\eta \le 0.02$ (Prop. 3) and undecayed ridge $\mu_{\mathrm{sh}} > 0$ (Prop. 4). |
| **High-Capacity Nonlinear Backbone (`HistGBR`)** | **`PD-Base` (or `EWMA-PM` for tariffs only)** | `HistGBR` ($19.8\,\text{ms/query}$) absorbs static curvature offline; LODO calibrator gains collapse to null on later-acquired FusionBench ($p_{\mathrm{Holm}}=1.00$). | Use contextual calibration only if log-cost MAE telemetry is required. |
| **Uniform Prompt Inflation / Long Single-Domain Bursts** | **`PD-Base` alone** (no calibrator needed) | Scalar pacing is exact under uniform shift (Obs. 1: $0.8302$ vs. $0.8303$ oracle) and tracks bursts ($L \gtrsim 1/\eta$) without double-counting. | Never deploy `Static-λ` ($27\%\text{–}41\%$ fallback); ensure $\lambda_{\max} > \alpha\lambda^*$. |
| **Heavy-Tailed Long-Reasoning Pool (`o3-mini`, LRMs)** | **Provider `max_tokens` + Prepaid Hard Stop** | Ex-ante masks cannot prevent $1.08\times\text{–}1.69\times$ single-call overruns (Prop. 5); $19/20$ AutoBench models have $\mathrm{corr}(C,Q) < 0$. | Pair `train_p99_guard` with test-time token-budget caps [13, 22]. |

*Table 7: Practitioner regime deployment guide answering RQ1–RQ4 (SLA = service-level agreement). Never deploy `Static-λ`, `Unbounded-RLS` or Joseph-unregularized RLS over multi-hour horizons, exploration-free greedy label bias updates, flat-prior OOD quality shrinkage, or global convex-hull model pruning.*

### Limitations and Threats to Validity

Five explicit limitations bound our conclusions:

1. *Latent reasoning variance and negative $\mathrm{corr}(C,Q)$:* Ex-ante prompt cues cannot foresee stochastic internal CoT length on GPQA, MATH, or AutoBench-2026-10.
2. *Nonlinear attenuation and domain bursts:* Strong `HistGBR` predictors leave minimal LODO headroom on later-acquired FusionBench, while long single-domain bursts ($L \gtrsim 1/\eta$) let scalar $\lambda_t$ track blocks temporally.
3. *Passive price-cut blindness:* Without exploration or provider tariff webhooks, receipt-only trackers catch hikes on active arms but miss cuts on unchosen models.
4. *Soft-guard tail overruns:* Single heavy-tailed calls breach ex-ante reserve guards by $1.08\times\text{–}1.69\times$ (Proposition 5).
5. *Modest cluster power and governance:* Small cluster sizes ($n = 4\text{–}10$) limit Holm power for $0.15\text{–}0.35\,\text{pp}$ effects, global 42-test pooling attenuates significance ($p_{\mathrm{Holm}} = 0.328$), and the pooled $n = 9$ shock comparison and decoupled ablation are exploratory. Pre-run adjustments (joining raw prompt text on AutoBench [$N = 203 \to 201$] and `deepseek-r1` OLS tariff alignment; Appendix B) rely on immutable code invariance and chronological artifact records rather than an external public registry.

### Ethical Considerations and AI-Assistance Disclosure

All four datasets (SPROUT, RouterBench, FusionBench, and AutoBench-2026-10) are public, de-identified benchmarks containing zero personally identifiable information (PII); no human subjects were recruited and no live commercial API traffic was generated. Automated AI research, coding, mathematical verification, and editorial assistants were used for software scaffolding, proof checking, self-conducted hostile review, and prose refinement under continuous human oversight. Every quantitative claim, statistical test, dataset checksum, and citation entry was checked by the author against deterministic re-runs of the same pipeline and against primary upstream sources; this is not an independent replication.

### Conclusion

Label-free online multi-LLM routing under cumulative dollar budgets obeys a clear geometric and statistical structure. Scalar shadow-price pacing handles uniform cost scaling effortlessly (Observation 1), yet fails provably under heterogeneous domain or model shifts (Theorem 1). This mismatch causes cross-slice starvation, concavity-driven oscillation loss, and single-call budget tail breaches under soft guards (Propositions 2–5). Across 40,785 paired method-runs under clustered Holm–Bonferroni testing, no single receipt-only calibrator dominates every regime. Hierarchical calibration loses to simple per-model smoothing on tariff shocks due to slower forgetting and $43.4\%$ shared-intercept spillover. Practitioners gain most by matching minimal tools to the dominant shift: `EWMA-PM` for API tariff drift, and `BiCaR-Shared` with fast linear backbones ($1.69\,\text{ms/query}$) for shared prompt-structure shifts. Production systems should also enforce undecayed ridge regularization against long-horizon RLS collapse and provider token caps for heavy-tailed reasoning models.

---

### Post-Review Corrections (2026-12-09)

This paragraph takes precedence over any earlier sentence in the paper. Every number in it comes from a re-run logged in `review_fixes_2026-12-09/`. Details are in `CHANGES_2026-12-09.md` and `REPRODUCIBILITY.md`.

- (i) The $+1.64$ pp `BiCaR-Shared`$-$`EWMA-PM` matched-spend Pareto gap is a single held-out-domain cell (RouterBench Ridge, MBPP). Across all four Pareto scenarios the gap is $-0.25$ pp on average (median $-0.51$ pp; 2/4 positive). Across 20 Suite-1 dataset$\times$backbone$\times$domain cells it is $+0.23$ pp (median $+0.19$ pp; 16/20 positive).

- (ii) Under stationary costs, equivalence is *not* established. On fresh X4v2 workloads ($n=14$ domain clusters), the `EWMA-PM`$-$None contrast is $+0.063$ pp held-out (95% CI $[-0.21,+0.34]$; TOST $p=0.101$ at $\pm0.25$ pp and $p=0.056$ at $\pm0.30$ pp) and $-0.070$ pp in-distribution (CI $[-0.64,+0.39]$; TOST $p=0.260$ / $0.206$).

- (iii) The held-out simulated tariff-shift mean of $+2.13$ pp is driven by one domain (`kandk`, $+33.4$ pp). The median is $-0.11$ pp, 6/14 domains are positive, and the mean without `kandk` is $-0.28$ pp. Family means are $+5.56$ vs. $-0.45$ pp, and the leave-one-domain-out range is $[-0.28,+2.78]$ pp. The in-distribution shift gain is robust (median $+0.84$ pp, 14/14 positive).

- (iv) All re-runs were done by the author with the same pipeline. In the pinned environment they match the committed tables exactly. They are not independent replications, and newer library versions drift by up to a few tenths of a pp. Four of the eight registry files are byte-identical on re-acquisition; the other four match on rows and content only. FusionBench and AutoBench were acquired later and are prompt-disjoint, but they are not blind.

- (v) The X5v2 "hard stop" looked at the realised bill before admitting a call, so it is a hindsight diagnostic. A deployable ex-ante cap admits an arm only if a validation-quantile upper bound on its bill fits the remaining budget, and abstains otherwise. Its best variant (max bound + `EWMA-PM`) reaches 65.04 pp on the stationary held-out stream with 0% of traces over budget, and 63.25 pp under a $5\times$ hike with 8.9% of traces over budget (max spend/$B$ $=1.031$; $1.094$ worst over all tested budgets). No tested ex-ante rule guarantees spend $\le B$, consistent with Proposition 5.

- (vi) The offline LP oracle's quality ($0.9827$ / $0.8793$) equals the exact HiGHS LP optimum on all 900 streams (900/900 feasible). Its printed $B/b$ was not measured; the measured minimum-cost optimal spend is $0.599$ / $0.509$.

- (vii) Citation [42] (arXiv:2604.08075) replaces an earlier arXiv listing that was withdrawn as its duplicate.


## Appendix A: Proofs and 40,000-Query Monte Carlo Verification

**Proof of Proposition 1, Lemma 1, and Theorem 1.** For Proposition 1, forming the Lagrangian $\mathcal{L}(\{p_t\}, \lambda) = \lambda b + \frac{1}{T}\sum_{t=1}^T \sum_m p_{t,m}(q_{t,m} - \lambda c_{t,m})$ decouples maximization over the compact simplex product $\Delta_M^T$ across $t$, yielding Equation (2) by LP strong duality with at most one fractional query in a basic optimal solution. For Lemma 1, subtracting $\mathbb{E}_x[\langle \Pi(x), q(x) \rangle]$ from $Q^*(b) = \lambda^* b + \mathbb{E}_x[\max_k(q_k(x) - \lambda^* c_k(x))]$ and adding/subtracting $\lambda^*\mathbb{E}_x[\langle \Pi(x), c(x) \rangle]$ yields Equation (3), whose terms are both nonnegative for any feasible $\Pi$. For Theorem 1, fix any scalar $\lambda \ge 0$. If $\lambda > \tau_{\mathrm{low}}$, then for every $x \in \mathcal{S}_{\mathrm{low}}$, $(q_i - \lambda \hat{c}_i) - (q_j - \lambda \hat{c}_j) = (\hat{c}_j - \hat{c}_i)(\lambda - r_{i\to j}^{\mathrm{hat}}(x)) > 0$, forcing $m_{\mathrm{uncal}}(x;\lambda) \neq j$ and $\Delta_{\mathrm{Lag}} \ge \varepsilon$. Symmetrically, if $\lambda \le \tau_{\mathrm{low}} < \tau_{\mathrm{high}}$, then $j'$ dominates $i'$ on $\mathcal{S}_{\mathrm{high}}$, forcing $\Delta_{\mathrm{Lag}} \ge \varepsilon$. Hence $\mathbb{E}_x[\Delta_{\mathrm{Lag}}(x, m_{\mathrm{uncal}}(x;\lambda); \lambda^*)] \ge \varepsilon \min\{\mathbb{P}(\mathcal{S}_{\mathrm{low}}), \mathbb{P}(\mathcal{S}_{\mathrm{high}})\}$ uniformly over $\lambda \ge 0$. On an i.i.d. stream where $\lambda_t \perp\!\!\!\perp x_t$, the average randomized policy $\bar{\Pi}(x) = \int_0^\infty e_{m_{\mathrm{uncal}}(x;\lambda)}\,d\bar{\mathcal{L}}(\lambda)$ is feasible by expected budget feasibility, and applying Lemma 1 plus Fubini's theorem (swapping expectation order) establishes Part (2).

**Proof Sketch of Propositions 2, 3, 4, Corollary 4.1, and Proposition 5.** For Proposition 2, revealed preference yields non-increasing $C_s(\theta)$ and $Q_s(\theta_1) - Q_s(\theta_2) \ge \theta_1(C_s(\theta_1) - C_s(\theta_2))$ for $\theta_2 > \theta_1$; because $\theta_{\mathrm{ID}}/\theta_{\mathrm{OOD}} = \rho_{\mathrm{OOD}}/\rho_{\mathrm{ID}} \neq 1$, budget clearing places $\lambda^*$ strictly between $\theta_{\mathrm{ID}}$ and $\theta_{\mathrm{OOD}}$. For Proposition 3, $Q^*(b)$ is concave and non-decreasing as the optimal value of an LP in its RHS $b$; because $Q(\lambda_t) \le Q^*(B_t)$ pointwise by feasibility at spend $B_t$, Jensen's inequality gives $\mathbb{E}[Q(\lambda_t)] \le \mathbb{E}[Q^*(B_t)] \le Q^*(\bar{b}) \le Q^*(b)$, tightening by $\frac{\alpha_Q}{2}\mathrm{Var}(B_t)$ under $\alpha_Q$-strong concavity. For Proposition 4, unrolling $A_t = \sum_{s=1}^t \gamma^{t-s}\psi_s\psi_s^\top \succeq 0$ gives $v^\top(A_t + \mu I)v \ge \mu\|v\|_2^2$, $\|A_t\|_2 < R^2/(1-\gamma)$, and $\|g_t\|_2 < B_z R/(1-\gamma)$. For Corollary 4.1, Sherman–Morrison induction yields $P_t^{-1} = \gamma^t P_0^{-1} + A_t$, so Cauchy–Schwarz on $v \perp \mathrm{span}\{\psi_1,\dots,\psi_t\}$ gives $v^\top P_t v \ge \lambda_{\min}(P_0)\|v\|_2^2\gamma^{-t}$. For Proposition 5, since $m_t$ is fixed before $c_{t,m_t}$ is revealed, cumulative spend exceeds $B$ immediately on the positive-probability event $\{c_{t,m_t} > B - C_{\mathrm{cum},t-1}\}$.

| Formal Result | Synthetic Test Metric (`seed=42`, $N_{\mathrm{MC}} = 40{,}000$) | Exact Observed Value | Analytical Check |
|---|---|---:|---|
| Observation 1 | Uniform KKT gap ($\alpha = 3.0$) / $\tilde{\lambda}/\lambda^*$ | `0.000000` / `3.000000` | Exact $0$ / exact $\alpha = 3$ |
| Theorem 1 | Uncalibrated vs. KKT-calibrated quality ($\rho_{\mathrm{OOD}}=[1,1.5,4]$) | `0.763260` vs. `0.783929` | $\Delta Q_{\mathrm{KKT}} = +2.067\,\text{pp} > 0$ |
| Proposition 2 | ID starvation / Calibrated ID recovery | `-4.669 pp` / `+6.149 pp` | $\lambda_{\mathrm{mix}} = 0.4277 > \lambda_{\mathrm{ID}}^* = 0.3160$ |
| Proposition 4 | Discounted ridge $\max\|w_t\|_2$ vs. upper bound | `0.4385` vs. `30.6186` | $69.8\times$ safety margin |
| Corollary 4.1 | `Unbounded-RLS` $\lambda_{\max}(P_{1000})$ ($\gamma=0.99, P_0=0.25I$) | `5790.891275897701` | Matches $0.25\cdot 0.99^{-1000}$ to 15 digits |

*Table A1: Exact Monte Carlo verification of theoretical results.*

---

## Appendix B: Forensic Data-Hygiene Sensitivity and Budget Tail Quantiles

1. **FusionBench `deepseek-r1` Tariff Audit:** Across all 6,286 queries, recorded `deepseek-r1` costs match official pricing ($\$0.55$/1M input, $\$2.19$/1M output [35], Table 8) to standard 64-bit floating-point (IEEE-754) precision ($8.67 \times 10^{-19}$ USD). Upstream metadata, however, retained stale Together AI columns ($\$3.00/\$7.00$, ratio $0.302\times$). Study 1 LODO uses recorded `cost` directly and is $100\%$ unaffected. Re-running Study 2 FusionBench shocks with leak-free train-only 2-parameter OLS tariff recovery reproduces $\$0.550000/\$2.190000$ across all three splits. It widens `EWMA-PM`'s accuracy lead over `BiCaR-Hier` from $-0.034\,\text{pp}$ to $-0.042\,\text{pp}$ ($1/4$ models; secondary cell-level `EWMA-PM` vs. `PD-Base` $9/12$ cells, uncorrected $p = 0.0425$).
2. **AutoBench-2026-10 Raw-Text Join & Leak-Free Split Sensitivity:** Joining upstream raw-text questions with the evaluation matrix retains $N = 201$ complete prompts out of 203 raw matrix rows. Auditing our primary Study 4 runner uncovered in-sample $\lambda_0$ initialization across the 201 prompts. Re-running on a strict disjoint 50/15/35 train/val/test split reproduces identical null accuracy deltas (`Ridge`: `PD-Base` $0.9335$ vs. calibrators $0.9327\text{–}0.9331$, `Oracle-Cost PD` $0.9315$; `HistGBR`: $0.9286$ vs. $0.9260\text{–}0.9272$). Tail overruns remain $1.39\times\text{–}1.66\times$ on the disjoint split (`Oracle-Cost PD` $1.026\times\text{–}1.032\times$, $0.0\% > 5\%$), consistent with the primary suite's $1.686\times$ (`Oracle-Cost PD` $1.023\times$) in Table B1.
3. **Budget Tail Quantiles Across All Studies:** Median $\mathrm{Spend}/B$ lies in $[0.951, 0.999]$ across every study. Table B1 reports 99th-percentile and worst-case $\mathrm{Spend}/B$ tails for `BiCaR-Hier`, `EWMA-PM`, and `Oracle-Cost PD` (primary AutoBench suite; exploratory `train_p99_guard` lowers worst-case AutoBench spend to $1.033\times$ [Ridge] and $1.132\times$ [HistGBR]).

| Evaluation Study | `BiCaR-Hier` (p99 / Max) | `EWMA-PM` (p99 / Max) | `Oracle-Cost PD` (p99 / Max) |
|---|---:|---:|---:|
| Study 1: SPROUT+RB Multi-Split LODO | 1.013 / 1.038 | 1.014 / 1.038 | 1.001 / 1.003 |
| Study 1: Later-acquired FusionBench LODO | 1.009 / 1.020 | 1.009 / 1.023 | 1.003 / 1.005 |
| Study 2: SPROUT Token-Table Shocks | 1.078 / 1.084 | 1.063 / 1.082 | 1.001 / 1.002 |
| Study 2: Multi-Split Bill Drift | 1.052 / 1.106 | 1.068 / 1.071 | 1.001 / 1.002 |
| Study 4: AutoBench Primary Contextual | 1.453 / 1.686 | 1.281 / 1.623 | 1.021 / 1.023 |

*Table B1: 99th-percentile and worst-case stream spend ratios ($\mathrm{Spend}/B$) across primary evaluation studies (additional Pareto sweep reaches $1.127\times$ for `EWMA-PM`, and retrospective 3-benchmark shocks reach $1.269\times$ for `Pathwise-Pacer`).*

---

## Appendix C: Hyperparameters, Protocol Governance, and Reproducibility

All studies share frozen defaults: dual step $\eta = 0.02$, EMA smoothing $\beta_{\mathrm{ema}} = 0.10$, `EWMA-PM` $(\gamma_{\mathrm{pm}}=0.95, \mu_{\mathrm{pm}}=2.0)$, `BiCaR-Shared` $(\gamma_{\mathrm{sh}}=0.992, \mu_{\mathrm{sh}}=30.0, d_{\mathrm{sh}}=19)$, and `BiCaR-Hier` per-model $(\gamma_m=0.985, \mu_m=15.0, d_m=2)$. Token baselines use `Receipt-Scalar` ($\gamma_{\mathrm{rc}}=0.60$) and `Receipt-IO` ($\gamma_{\mathrm{io}}=0.70, \mu_{\mathrm{io}}=10^{-4}$), with clips $B_z = 3.0$, $[-2.2, 2.5]$, and $1.15\times$ reserve slack.

All eight raw dataset files pass SHA-256 verification and all 13 deterministic unit-invariant tests pass. A same-pipeline single-threaded re-run (not an independent replication) confirms exact floating-point metric parity ($\max|\Delta| = 0.0$) across all 68,416 numeric entries of our statistical, sensitivity, and diagnostic pipeline (2,776 JSON fields, 1,620 FusionBench OLS rows, 1,920 AutoBench disjoint-split rows, and all generated tables and figures), alongside prior same-pipeline exact-match re-runs on 6,945 core rescue rows spanning all four benchmarks and 560 retrospective slice rows.

---

## References

[1] Qitian Jason Hu, Jacob Bieker, Xiuyu Li, Nan Jiang, Benjamin Keigwin, Gaurav Ranganath, Kurt Keutzer, and Shriyash Kaustubh Upadhyay. *RouterBench: A Benchmark for Multi-LLM Routing System*. arXiv:2403.12031, 2024.  
[2] Isaac Ong, Amjad Almahairi, Vincent Wu, Wei-Lin Chiang, Tianhao Wu, Joseph E. Gonzalez, M. Waleed Kadous, and Ion Stoica. *RouteLLM: Learning to Route LLMs with Preference Data*. International Conference on Learning Representations (ICLR), arXiv:2406.18665, 2025.  
[3] Dujian Ding, Ankur Mallick, Chi Wang, Robert Sim, Subhabrata Mukherjee, Victor Rühle, Laks V. S. Lakshmanan, and Ahmed Hassan Awadallah. *Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing*. International Conference on Learning Representations (ICLR), arXiv:2404.14618, 2024.  
[4] Jasper Dekoninck, Maximilian Baader, and Martin Vechev. *A Unified Approach to Routing and Cascading for LLMs*. Proceedings of the 42nd International Conference on Machine Learning (ICML), Vol. 267, arXiv:2410.10347, 2025.  
[5] Seamus Somerstep, Felipe Maia Polo, Allysson Flavio Melo de Oliveira, Prattyush Mangal, Mírian Silva, Onkar Bhardwaj, Mikhail Yurochkin, and Subha Maity. *CARROT: A Cost Aware Rate Optimal Router*. arXiv:2502.03261, 2025.  
[6] Pranjal Aggarwal, Aman Madaan, Ankit Anand, Srividya Pranavi Potharaju, Swaroop Mishra, Pei Zhou, Aditya Gupta, Dheeraj Rajagopal, Karthik Kappaganthu, Yiming Yang, Shyam Upadhyay, Manaal Faruqui, and Mausam. *AutoMix: Automatically Mixing Language Models*. Advances in Neural Information Processing Systems (NeurIPS), Vol. 37, arXiv:2310.12963, 2024.  
[7] Lingjiao Chen, Matei Zaharia, and James Zou. *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance*. Transactions on Machine Learning Research, arXiv:2305.05176, 2024.  
[8] Yu-Neng Chuang, Prathusha Kameswara Sarma, Parikshit Gopalan, John Boccio, Sara Bolouki, Xia Hu, and Helen Zhou. *Learning to Route LLMs with Confidence Tokens*. Proceedings of the 42nd International Conference on Machine Learning (ICML), Vol. 267, pp. 10859–10878, arXiv:2410.13284, 2025.  
[9] Wittawat Jitkrittum, Harikrishna Narasimhan, Ankit Singh Rawat, Jeevesh Juneja, Congchao Wang, Zifeng Wang, Alec Go, Chen-Yu Lee, Pradeep Shenoy, Rina Panigrahy, Aditya Krishna Menon, and Sanjiv Kumar. *Universal Model Routing for Efficient LLM Inference*. International Conference on Learning Representations (ICLR), arXiv:2502.08773, 2026.  
[10] Hao Li, Yiqun Zhang, Zhaoyan Guo, Chenxu Wang, Shengji Tang, Qiaosheng Zhang, Yang Chen, Biqing Qi, Peng Ye, Lei Bai, Zhen Wang, and Shuyue Hu. *LLMRouterBench: A Massive Benchmark and Unified Framework for LLM Routing*. Findings of the Association for Computational Linguistics: ACL 2026, pp. 37733–37754, arXiv:2601.07206, 2026.  
[11] Kai Mei, Wujiang Xu, Ming-Hao Guo, Shu-Hang Lin, and Yongfeng Zhang. *OmniRouter: Budget and Performance Controllable Multi-LLM Routing*. ACM SIGKDD Explorations Newsletter, 27(2):107–116, 2025.  
[12] Neel Guha, Mayee F. Chen, Trevor Chow, Ishan S. Khare, and Christopher Ré. *Smoothie: Label Free Language Model Routing*. Advances in Neural Information Processing Systems (NeurIPS), Vol. 37, pp. 127645–127672, arXiv:2412.04692, 2024.  
[13] Jiayuan Su, Fulin Lin, Zhaopeng Feng, Han Zheng, Teng Wang, Zhenyu Xiao, Xinlong Zhao, Zuozhu Liu, Lu Cheng, and Hongwei Wang. *CP-Router: An Uncertainty-Aware Router Between LLM and LRM*. Proceedings of the AAAI Conference on Artificial Intelligence (AAAI), Vol. 40(39), pp. 33065–33073, arXiv:2505.19970, 2026.  
[14] Sai Hao, Hao Zeng, Hongxin Wei, and Bingyi Jing. *RACER: Risk-Aware Calibrated Efficient Routing for Large Language Models*. arXiv:2603.06616, 2026.  
[15] Varun Kotte. *UCCI: Calibrated Uncertainty for Cost-Optimal LLM Cascade Routing*. arXiv:2605.18796, 2026.  
[16] Siva Rajesh Kasa, Santhosh Kumar Kasa, and Karan Gupta. *CopRoute: Dependence-Aware Conformal Routing for Language Models*. arXiv:2610.13276, 2026.  
[17] Minxuan Hu, Qishi Zhan, Ziheng Chen, Zhengtao Yao, Zihan Dong, Jiayu Yi, and Wenxi Sun. *When the Cheapest Feasible Router Fails: Auditing Deployment Commitments in Cost-Aware LLM Routing*. arXiv:2611.20417, 2026.  
[18] Pranoy Panda, Raghav Magazine, Chaitanya Devaguptapu, Sho Takemori, and Vishal Sharma. *Adaptive LLM Routing under Budget Constraints*. Findings of the Association for Computational Linguistics: EMNLP 2025, pp. 23934–23949, arXiv:2508.21141, 2025.  
[19] Annette Taberner-Miller. *ParetoBandit: Budget-Paced Adaptive Routing for Non-Stationary LLM Serving*. arXiv:2604.00136, 2026.  
[20] Ameya Anjarlekar, S. Rasoul Etesami, and R. Srikant. *Chance-Constrained Personalized LLM Routing with Online Preference Learning*. arXiv:2610.22695, 2026.  
[21] Hanzhang Qin, Sophie H. Yu, Yuewei Zhang, and Zhi-Hai Zhang. *Pathwise-Budgeted LLM Routing: Online Allocation with K-Bit Tail-Cost Learning*. arXiv:2611.05835, 2026.  
[22] Zhiyuan Zhai, Bingcong Li, Bingnan Xiao, Ming Li, and Xin Wang. *Adaptive Test-Time Compute Allocation for Reasoning LLMs via Constrained Policy Optimization*. arXiv:2604.14853, 2026.  
[23] Ashwinkumar Badanidiyuru, Robert Kleinberg, and Aleksandrs Slivkins. *Bandits with Knapsacks*. Proceedings of the 54th Annual IEEE Symposium on Foundations of Computer Science (FOCS), pp. 207–216, 2013.  
[24] Santiago Balseiro, Haihao Lu, and Vahab Mirrokni. *The Best of Many Worlds: Dual Mirror Descent for Online Allocation Problems*. Operations Research, 71(1):101–119, 2023.  
[25] Nicole Immorlica, Karthik Abinav Sankararaman, Robert E. Schapire, and Aleksandrs Slivkins. *Adversarial Bandits with Knapsacks*. Journal of the ACM, 69(6):40:1–40:47, 2022.  
[26] Shang Liu, Jiashuo Jiang, and Xiaocheng Li. *Non-Stationary Bandits with Knapsacks*. Advances in Neural Information Processing Systems (NeurIPS), Vol. 35, pp. 16522–16532, 2022.  
[27] Brendan Lucier, Sarath Pattathil, Aleksandrs Slivkins, and Mengxiao Zhang. *Autobidders with Budget and ROI Constraints: Efficiency, Regret, and Pacing Dynamics*. Proceedings of the 37th Annual Conference on Learning Theory (COLT), Vol. 247, pp. 3642–3643, arXiv:2301.13306, 2024.  
[28] Olivier Ledoit and Michael Wolf. *A well-conditioned estimator for large-dimensional covariance matrices*. Journal of Multivariate Analysis, 88(2):365–411, 2004.  
[29] Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger. *On Calibration of Modern Neural Networks*. Proceedings of the 34th International Conference on Machine Learning (ICML), Vol. 70, pp. 1321–1330, arXiv:1706.04599, 2017.  
[30] Yaniv Ovadia, Emily Fertig, Jie Ren, Zachary Nado, D. Sculley, Sebastian Nowozin, Joshua V. Dillon, Balaji Lakshminarayanan, and Jasper Snoek. *Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift*. Advances in Neural Information Processing Systems (NeurIPS), Vol. 32, pp. 13969–13980, arXiv:1906.02530, 2019.  
[31] Yiyou Sun, Yifei Ming, Xiaojin Zhu, and Yixuan Li. *Out-of-Distribution Detection with Deep Nearest Neighbors*. Proceedings of the 39th International Conference on Machine Learning (ICML), Vol. 162, pp. 20827–20840, arXiv:2204.06507, 2022.  
[32] Jingkang Yang, Kaiyang Zhou, Yixuan Li, and Ziwei Liu. *Generalized Out-of-Distribution Detection: A Survey*. International Journal of Computer Vision, 132:5635–5662, 2024.  
[33] Jeremias Traub, Till J. Bungert, Carsten T. Lüth, Michael Baumgartner, Klaus H. Maier-Hein, Lena Maier-Hein, and Paul F. Jäger. *Overcoming Common Flaws in the Evaluation of Selective Classification Systems*. Advances in Neural Information Processing Systems (NeurIPS), Vol. 37, arXiv:2407.01032, 2024.  
[34] Frank Wilcoxon. *Individual Comparisons by Ranking Methods*. Biometrics Bulletin, 1(6):80–83, 1945.  
[35] Tao Feng, Haozhen Zhang, Zijie Lei, Pengrui Han, Mostofa Patwary, Mohammad Shoeybi, Bryan Catanzaro, and Jiaxuan You. *FusionFactory: Fusing LLM Capabilities with Multi-LLM Log Data*. Transactions on Machine Learning Research, arXiv:2507.10540, 2026.  
[36] Yoan Russac, Claire Vernade, and Olivier Cappé. *Weighted Linear Bandits for Non-Stationary Environments*. Advances in Neural Information Processing Systems (NeurIPS), Vol. 32, pp. 12040–12049, arXiv:1909.09146, 2019.  
[37] Mario E. Salgado, Graham C. Goodwin, and Richard H. Middleton. *Modified Least Squares Algorithm Incorporating Exponential Resetting and Forgetting*. International Journal of Control, 47(2):477–491, 1988.  
[38] Brian Lai and Dennis S. Bernstein. *Generalized Forgetting Recursive Least Squares: Stability and Robustness Guarantees*. IEEE Transactions on Automatic Control, 69(11):7646–7661, arXiv:2308.04259, 2024.  
[39] Lihong Li, Wei Chu, John Langford, and Robert E. Schapire. *A Contextual-Bandit Approach to Personalized News Article Recommendation*. Proceedings of the 19th International Conference on World Wide Web (WWW), pp. 661–670, arXiv:1003.0146, 2010.  
[40] Andreas Buja, Trevor Hastie, and Robert Tibshirani. *Linear Smoothers and Additive Models*. The Annals of Statistics, 17(2):453–555, 1989.  
[41] Shipra Agrawal and Nikhil R. Devanur. *Linear Contextual Bandits with Knapsacks*. Advances in Neural Information Processing Systems (NeurIPS), Vol. 29, pp. 3450–3458, arXiv:1507.06738, 2016.  
[42] Xunzhuo Liu, Bowei He, Xue Liu, Andy Luo, Haichen Zhang, and Huamin Chen. *Dual-Pool Token-Budget Routing for Cost-Efficient and Reliable LLM Serving*. arXiv:2604.08075, 2026. (Supersedes an earlier arXiv listing withdrawn on 2026-04-14 as a duplicate.)  
[43] Cheung Hao Lee and Patrick Wong. *Drift-Aware LLM Routing with Sparse Contexts and Shared Budgets*. arXiv:2609.00662, 2026.  
[44] Yifei Li, Zihui Gao, and Laks V. S. Lakshmanan. *WISERouter: LLM Routing with Workload Budget Constraint*. arXiv:2607.23765, 2026.  
[45] Herbert Woisetschläger, Arastun Mammadli, Ryan Zhang, and Shiqiang Wang. *Cost-Optimal LLM Routing with Limited User Feedback under User Satisfaction Guarantees*. arXiv:2606.19376, 2026.  
[46] Guannan Lai, Long Chen, and Han-Jia Ye. *When LLM Routers Overpay: The Cost of Strong-Model Preference*. Advances in Neural Information Processing Systems (NeurIPS), arXiv:2602.03478, 2026.  
[47] Wang Wei, Tiankai Yang, Hongjie Chen, Yue Zhao, Franck Dernoncourt, Ryan A. Rossi, and Hoda Eldardiry. *Learning to Route LLMs from Bandit Feedback: One Policy, Many Trade-offs*. arXiv:2510.07429, 2025.  
[48] Zhendong Guo, Wenchao Bai, and Jiahui Jin. *Pricing Online LLM Services with Data-Calibrated Stackelberg Routing Game*. Proceedings of the AAAI Conference on Artificial Intelligence (AAAI), Vol. 40(20), pp. 17005–17013, arXiv:2511.09062, 2026.  
[49] T. R. Fortescue, L. S. Kershenbaum, and B. E. Ydstie. *Implementation of self-tuning regulators with variable forgetting factors*. Automatica, 17(6):831–835, 1981.  
[50] R. M. Johnstone, C. Richard Johnson, Jr., Robert R. Bitmead, and Brian D. O. Anderson. *Exponential convergence of recursive least squares with exponential forgetting factor*. Systems & Control Letters, 2(2):77–82, 1982.  
[51] Rudolf Kulhavý and Miroslav Kárný. *Tracking of slowly varying parameters by directional forgetting*. Proceedings of the 9th IFAC World Congress, Vol. 17(2), pp. 687–692, 1984.  
[52] Sergio Bittanti, Paolo Bolzern, and Marco Campi. *Convergence and exponential convergence of identification algorithms with directional forgetting factor*. Automatica, 26(5):929–932, 1990.  
[53] Eisuke Horita, Keita Sumiya, Hiroyuki Urakami, and Satoru Mitsuishi. *A Leaky RLS Algorithm: Its Optimality and Implementation*. IEEE Transactions on Signal Processing, 52(10):2924–2936, 2004.  
[54] Gerald J. Bierman. *Factorization Methods for Discrete Sequential Estimation*. Academic Press, 1977.  
[55] Graham C. Goodwin and Kwai Sang Sin. *Adaptive Filtering, Prediction and Control*. Prentice Hall, 1984.  
[56] Petros A. Ioannou and Jing Sun. *Robust Adaptive Control*. Prentice Hall, 1996.  
[57] Lennart Ljung. *System Identification: Theory for the User* (2nd ed.). Prentice Hall, 1999.  
[58] Ali H. Sayed. *Adaptive Filters*. Wiley-IEEE Press, 2008.
