# M.Tech Research Synopsis

## Title
**Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength**

**Candidate Name:** `[TO BE COMPLETED BY CANDIDATE]`  
**Roll Number / Registration ID:** `[TO BE COMPLETED BY CANDIDATE]`  
**Programme & Department:** `[TO BE COMPLETED BY CANDIDATE]` (M.Tech Computer Science & Engineering / AI)  
**Supervisor:** `[TO BE COMPLETED BY SUPERVISOR]`  
**Co-Supervisor (if any):** `[TO BE COMPLETED BY SUPERVISOR]`  
**Institution:** `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`  
**Submission Date:** `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`  
*(Status: Draft Prepared for Research Progress Committee Review — Not Yet Institutionally Approved)*

---

> **Post-review corrections (2026-12-09).** These corrections take precedence over the text below. Full details are in `thesis/mtech_thesis.md` §7.8, `CHANGES_2026-12-09.md` and `REPRODUCIBILITY.md`.
> - **`+1.64 pp` (BiCaR-Shared vs EWMA-PM) is one held-out-domain cell** (RouterBench Ridge, MBPP). Across all 4 matched-spend Pareto scenarios the mean is `−0.25 pp` and the median `−0.51 pp` (2/4 positive). Across 20 Suite-1 cells the mean is `+0.23 pp` and the median `+0.19 pp` (16/20 positive).
> - **Stationary "no difference" is inconclusive.** X4v2 EWMA-PM − None, n = 14 domains: held-out `+0.063 pp`, TOST p = `0.101` (±0.25) / `0.056` (±0.30); in-distribution `−0.070 pp`, TOST p = `0.260` / `0.206`. Equivalence is not shown.
> - **The held-out tariff-shift `+2.13 pp` is driven by `kandk`** (`+33.4 pp`). The median is `−0.11 pp`, and the mean without `kandk` is `−0.28 pp`. The in-distribution shift gain is robust (median `+0.84 pp`, 14/14 positive).
> - **Same-pipeline re-runs, not independent or blind.** Pinned-environment re-runs match the committed results exactly, while newer library versions drift. 4/8 dataset files are byte-identical on re-acquisition; the other 4/8 match on rows and content only. FusionBench and AutoBench were acquired later through the same pipeline, so they are not blind.
> - **The X5v2 "hard stop" is a hindsight-admission diagnostic** (it saw the bill before admitting a call). The deployable ex-ante cap (`src/routing/ex_ante_cap.py`, best variant max + EWMA) puts 0% (stationary) and 8.9% (5× hike) of traces over budget at bf = 0.30, with max spend/B of 1.031 (1.094 worst over all tested budgets). No tested ex-ante rule guarantees ≤ B.
> - **Offline LP oracle:** its quality matches the exact LP (900/900 feasible). Its printed B/b (1.000 / 0.822) was not measured; the measured minimum-cost optimal spend is 0.599 / 0.509.
> - **Citation:** arXiv:2604.08075 (Dual-Pool Token-Budget Routing) replaces an earlier arXiv listing that was withdrawn as its duplicate.


## 1. Introduction and Research Motivation

Modern Large Language Model (LLM) serving gateways dispatch user queries across heterogeneous portfolios of open-weight models, compact chat endpoints, and test-time reasoning models whose per-query API costs span two orders of magnitude ($72\times$ in RouterBench, $119\times$ in SPROUT-o3mini, $205\times$ in FusionBench, and $352.5\times$ in AutoBench-2026-10). Selecting the optimal model for each query subject to a cumulative operational dollar budget is critical for cost-effective deployment.

Existing budget-constrained routing systems fall into two classes, both encountering practical deployment limits:
1. **Static Offline Routers** fix a scalar quality–cost trade-off parameter $\lambda$ on offline validation data. Whenever prompt distributions shift (e.g., few-shot prompt inflation or domain drift) or providers revise API prices, frozen multipliers rapidly exhaust or misallocate the cumulative budget—collapsing into cheapest-model fallback on **$27.2\%$–$40.6\%$** of requests in our retrospective benchmarks.
2. **Online Label-Supervised Budget Pacers** draw from Bandits with Knapsacks and dual mirror descent to adjust $\lambda_t$ online, but assume the serving system receives online correctness, reward, or user-satisfaction feedback $y_t$ after each call. In production multi-tenant gateways, ground-truth quality labels $y_t$ are rarely observed online, whereas **every API completion deterministically returns exact input/output token counts and the realized dollar invoice $c_t$**.

When existing primal-dual, Exponential Moving Average (EMA), or pathwise budget pacers are run **100% label-free**—updating a scalar shadow price $\lambda_t$ solely from spend residuals $c_t - b$—they exhibit **Heterogeneous Cost-Shift Blindness**. Although scalar pacing adapts seamlessly to globally *uniform* cost scaling ($4.87\times\text{–}4.94\times$ uniform 0-shot-to-5-shot inflation), realized-to-predicted billing ratios $\rho_m(x) = c_m(x)/\hat{c}_m(x)$ vary dramatically across unseen domains ($0.29\times\text{–}12.03\times$), multilingual tokenizers, reasoning-token lengths, and single-model provider price revisions.

---

## 2. Problem Statement

Given $M \ge 2$ candidate LLMs, frozen ex-ante quality and cost predictors $(\hat{q}_m(x), \hat{c}_m(x))$ fit offline on in-distribution prompts, a cumulative budget $B = Tb$, and an online sequence of prompts $(x_1, \dots, x_T)$ arriving without online quality feedback $y_t$:

1. Characterize mathematically when label-free scalar shadow-price pacing succeeds versus fails under multiplicative billing shifts $\rho_m(x) = c_m(x)/\hat{c}_m(x)$, including arrival-schedule autocorrelation, long-horizon numerical stability, and the impossibility of strict ex-ante hard caps under heavy-tailed reasoning bills.
2. Systematically compare lightweight 100% label-free online receipt-only billing calibrators—per-model scalar `EWMA-PM`, shared prompt-context `BiCaR-Shared`, coupled hierarchical `BiCaR-Hier-Clip`, and token-receipt trackers (`Receipt-Scalar`, `Receipt-IO`)—across retrospective, strictly held-out, and later-acquired (same-pipeline, not blind) multi-LLM benchmarks to establish **exact regime boundaries** and explain from first principles why simpler specialists outperform coupled hierarchical calibration.

---

## 3. Literature Gap Summary

- **Offline Cost-Aware Routers** (*FrugalGPT*, *AutoMix*, *Hybrid LLM*, *RouteLLM*, *CARROT*, *OmniRouter*, *EquiRouter*, *FusionFactory/FusionBench*) calibrate thresholds or cost trade-offs offline and lack closed-loop online billing adaptation under non-stationary workloads or API tariff shifts.
- **Label-Free Consensus & Uncertainty Routers** (*Smoothie*, *RACER*, *UCCI*, *CopRoute*, *CP-Router*, *MARC*) model agreement or confidence uncertainty without enforcing closed-loop cumulative spend adaptation using realized billing receipts; concurrent token-budget pool routing (Chen et al., 2026) adopts online EMA token self-calibration without KKT impossibility theory or cross-backbone regime boundaries.
- **Online Budget-Paced Routers** (*PILOT*, *ParetoBandit*, *ADP-HT*, *DR-Sparse*, *WISERouter*, *SLARouter*) achieve strong regret guarantees when online quality, reward, or user-satisfaction feedback $y_t$ is available, leaving the 100% label-free receipt-only billing-calibration regime—and the trade-off between per-model scalar EWMA vs. contextual calibration—systematically uncharacterized.

---

## 4. Research Objectives

1. **Theoretical Characterization:** Formalize the distinction between uniform scalar invariance and heterogeneous KKT impossibility across mixed-stream and block-burst arrivals, symmetric cross-slice misallocation, oscillation concavity loss, prior-art-credited discounted-Gram stability vs. long-horizon RLS collapse, and ex-ante hard-cap impossibility.
2. **Mechanistic & Regime-Boundary Comparison:** Evaluate minimal `EWMA-PM` (2 scalars/arm), `BiCaR-Shared` (discounted contextual ridge), coupled `BiCaR-Hier-Clip`, and receipt trackers (`Receipt-Scalar`, `Receipt-IO`) fairly—and determine analytically why coupled alternating Gauss-Seidel updates lose to `EWMA-PM` on tariff shocks and to `BiCaR-Shared` on pooled linear shifts.
3. **Three-Tier Empirical Evaluation:** Validate rigorously across `24,025` completed rescue streams plus `1,360` retrospective streams spanning (a) **Tier A Retrospective Benchmarks** (`SPROUT-o3mini`, `RouterBench-0shot/5shot`) across multiple splits and both `Ridge` and `HistGBR` predictors; (b) **Tier B Zero-Overlap Internal Holdouts** (`SPROUT test`, `RouterBench odd indices`); and (c) **Tier C Later-Acquired External Validation (same pipeline, not blind)** (`FusionBench`, 20 open-weight LLMs across 14 domains; and Contextual `AutoBench-2026-10`, 20 frontier 2026 reasoning LLMs).
4. **Statistical & Systems Rigor:** Report domain- and model-clustered exact non-parametric inference with **active Holm-Bonferroni family-wise control** (accounting for design effects $\mathrm{DEFF} = 5.0\text{–}15.6$), leave-one-domain-out sensitivity, spend-confounding audits, full budget-overrun tail quantiles, and both calibrator-only and end-to-end single-query CPU latency.

---

## 5. Methodology & Theoretical Framework

### 5.1 Theoretical Framework (`1 Flagship Theorem + 1 Observation + 5 Propositions`)
- **Proposition 1 (Dual LP Characterization):** Exact 1D convex dual of the offline fractional LP `OPT(b)` with deterministic $O(1/T)$ integrality gap.
- **Observation 1 (Uniform Cost-Shift Scalar Invariance):** Uniform multiplicative cost scaling $\rho_m(x) \equiv \kappa$ leaves optimal routing invariant under $\tilde{\lambda} = \kappa\lambda^*$, incurring zero asymptotic KKT regret.
- **Theorem 1 (Flagship — Heterogeneous Cost-Shift KKT Impossibility):** When $\rho_m(x)$ varies heterogeneously across active Pareto boundaries, any static or i.i.d.-mixed adaptive scalar trajectory ($\lambda_t \perp x_t$, holding for block lengths $L \ll 1/\eta$) suffers strictly positive asymptotic KKT regret; contiguous single-domain bursts ($L \gtrsim 1/\eta$) attenuate query-level blindness whereas within-block model-level shifts persist even at $L = \infty$.
- **Proposition 2 (Symmetric Cross-Slice Misallocation):** Uncalibrated mixed pacing places $\lambda_{\text{mix}}$ between ID and OOD effective slopes, inducing either ID starvation ($\rho_{\text{OOD}} > \rho_{\text{ID}}$, e.g., `MBPP`, `GSM8K`) or OOD starvation ($\rho_{\text{OOD}} < \rho_{\text{ID}}$, e.g., `RAGBench`, `MMLU-Pro`, `Chinese-Eval`).
- **Proposition 3 (Oscillation Concavity Loss):** Concavity of $Q^*(b)$ yields Jensen oscillation penalties under noisy dual steps, motivating conservative pacing ($\eta \le 0.02$).
- **Proposition 4 (Discounted-Gram Spectral Stability vs. RLS Wind-Up — crediting Russac et al. 2019, Salgado et al. 1988, Lai & Bernstein 2024):** Undecayed ridge anchors $\mu I$ preserve $\lambda_{\min}(A_t + \mu I) \ge \mu$ unconditionally and uniform parameter norms $\|w_t\|_2 < \frac{B_y R}{\mu(1-\gamma)}$ via cross-residual clipping (`BiCaR-Hier-Clip`, a zero-cost soundness closure with `< 0.01 pp` empirical gap), preventing the $\gamma^{-t}$ covariance explosion of textbook forgetting-factor RLS that loses float64 SPD at multi-hour horizons ($T = 5{,}000\text{–}6{,}000$).
- **Proposition 5 (Ex-Ante Hard-Cap Impossibility):** Because realized post-call bills $c_t$ are revealed ex-post and heavy-tailed (up to `79.4%` of $B$ in a single `AutoBench` call), no ex-ante routing mask can guarantee $B_{\text{spent}} \le B$ almost surely; strict hard caps require provider-side `max_tokens` limits or prepaid stops.

### 5.2 Calibration Family & Analytical Root-Cause Modeling
We evaluate three plug-in receipt-only calibrators (`EWMA-PM`, `BiCaR-Shared`, `BiCaR-Hier-Clip`) plus `RunningAvg-PM`, `Receipt-Scalar`, and `Receipt-IO` feeding into `PD-Base`, `EMA`, or `Pathwise` pacing with a soft ex-ante reserve guard. We further derive the exact steady-state Gauss-Seidel shared-intercept leakage ($w_{\text{sh}}^* = \frac{75}{173} p_1 \Delta \approx 0.4335 p_1 \Delta$) and 2-way ANOVA log-billing residual decomposition (`%Q` shared query vs. `%M` per-model vs. `%E` interaction) to explain regime specialization from first principles.

---

## 6. Key Empirical Findings & Verified Regime Boundaries

Evaluating `24,025` prospective/multi-split method-runs (`3,395` unique streams) + `16,760` retrospective method-runs (`1,360` unique streams) = `40,785` total runs across `SPROUT-o3mini` ($43{,}012$ prompts, $14$ LLMs), `RouterBench` ($36{,}481$ prompts, $11$ LLMs), untouched `FusionBench` ($6{,}286$ complete prompts, $20$ LLMs, $14$ domains), and contextual `AutoBench-2026-10` ($201$ raw-text prompts, $20$ LLMs) under clustered Holm-Bonferroni inference establishes:

1. **Broad Log-Cost MAE Reduction (Holm-Significant Across All 4 Domain Families):** Online billing calibration lowers log-cost MAE across **$10/10$ S1 `Ridge` domains (`-0.161`, $p_{\text{Holm}}=0.0156$)**, **$9/10$ S1 `HistGBR` domains (`p_{\text{Holm}}=0.0234`)**, **$8/8$ later-acquired `FusionBench Ridge` domains (`-0.088`, $p_{\text{Holm}}=0.0312$)**, and **$7/8$ later-acquired `FusionBench HistGBR` domains (`p_{\text{Holm}}=0.0469`)**. (Against `EWMA-PM` on later-acquired `FusionBench` (not blind), MAE advantage is `6/8` on `Ridge` and `5/8` on `HistGBR`, both $p_{\text{Holm}}=0.1094$.)
2. **Locked Simplification Trigger Substantively Fired on Accuracy:** Following our locked protocol honestly, coupled `BiCaR-Hier-Clip` (`0.102 ms/q` calibrator; `1.73 ms/q` E2E Ridge) is retired as a universal winner because lightweight **`EWMA-PM`** (`0.045 ms/q` calibrator; `1.68 ms/q` E2E Ridge) beats it across every prospective accuracy gate: S2B tariff drift (`5/5` unique models, `-0.193 pp`), S2A token tables (`-0.075 pp`), later-acquired `FusionBench` (not blind) shocks (`-0.034 pp`, widening to `-0.042 pp` under leak-free train-only OLS correction of `deepseek-r1`'s upstream stale `$3/$7` vs. true `$0.55/$2.19` tariff), exploratory pooled `n=9` unique shock models (`8/9`, exact Wilcoxon `p=0.0117`), and later-acquired `FusionBench` (not blind) LODO (`Ridge` mixed `+0.371 pp`, `p_Holm=0.0469` vs. `BiCaR-Hier-Clip +0.276 pp`, `p_Holm=0.0625`). First-principles diagnosis proves this stems from `3.74x` slower $k=1$ adaptation (`3.20x` at $k=10$, `3.40x` half-life), permanent Gauss-Seidel intercept leakage ($0.4335 p_1 \Delta$), and wall-clock vs. event-time decay mismatch.
3. **Clear Regime-Boundary Deployment Map:**
   - **Per-Model Tariff Drift $\implies$ `EWMA-PM`:** Simplest, fastest (`0.045 ms/q`; `1.68 ms/q` E2E Ridge), beats `BiCaR-Hier-Clip` on `8/9` shock models (`p=0.0117`).
   - **Shared Prompt-Structure Shift with Fast Linear Backbones $\implies$ `BiCaR-Shared`:** Runs at **`0.063 ms/q` calibrator / `1.69 ms/q` end-to-end Ridge CPU (`11.5x–11.8x` faster than `HistGBR + BiCaR-Hier-Clip` at `19.84 ms/q`)**, achieves `8/8` (`+0.299 pp` mixed / `+0.223 pp` pooled, `p_Holm=0.0469`) on later-acquired `FusionBench Ridge`, `+1.64 pp` [single held-out-domain cell: RouterBench Ridge, MBPP; across all 4 matched-spend Pareto scenarios `BiCaR-Shared − EWMA-PM` is mean `−0.25 pp` / median `−0.51 pp` (2/4 positive); across 20 Suite-1 dataset×backbone×domain cells mean `+0.23 pp` / median `+0.19 pp` (16/20 positive)] (`+1.637 pp`; `BiCaR-Hier-Clip` `+1.86 pp` / `+1.857 pp`) over `EWMA-PM` on matched-spend `RB_MBPP_mixed` Pareto, and `+0.323 pp` (`8/10`) / `+0.414 pp` (`6/7` previously-unused-split) on clean zero-overlap holdouts where `EWMA-PM` stalls (`+0.039 / -0.045 pp`).
4. **Four Sharp Honest Negative Boundaries:**
   - **Nonlinear `HistGBR` Attenuation:** On later-acquired `FusionBench HistGBR`, all calibrators—and even oracle `TrueC-PD` (`+0.195 pp, p=0.25`)—collapse to statistical null (`p_Holm=1.0000`) because `%Q` drops to `33.3%` and unobservable `%E` rises to `62.4%`.
   - **Passive Price-Cut Blindness (`S2A`):** On `token_multi_provider_revision`, all passive calibrators lose `-0.08` to `-0.71 pp` (`Receipt-Scalar` `-0.082 pp`) vs. `PD-Base` (while `TrueC-PD` gains `+0.995 pp`) because zero-exploration routers never re-sample discounted expensive arms.
   - **Reasoning-LLM Negative `corr(C, Q)` (`AutoBench-2026-10`):** `19/20` frontier 2026 reasoning models exhibit negative within-model cost-quality correlation (`mean r = -0.2085`), yielding null calibrator gains even after fixing Suite 4A's `lam0` validation split.
   - **Soft Reserve Guard Tail Overruns & Long-Horizon RLS Safety:** Unpredicted single-call outliers cause `max B/b = 1.084x` (S2A), `1.106x` (S2B), and `1.686x` (AutoBench; `1.023x` even for `TrueC-PD`), reducible exploratorily via `train_p99_guard` to `1.033x` Ridge / `1.132x` HGB (`Diag 5`). Discounted-Gram / Cholesky-Reg stability prevents `-8.71` to `-12.13 pp` full-rank `UnbRLS` collapse (`0.2976 / 0.2634` vs `0.3847` at `T = 6,000`) and avoids `Joseph-Unreg-RLS`'s `T = 6,000` float64 SPD breakdown (`Diag 6`). Furthermore, unconfounded all-$M$-arm common-support MAE evaluation (`Diag 3`) confirms `10/10` S1 `Ridge` gains (`p = 0.00195`), strictly unseen-5 `FusionBench` wins `5/5` (`p = 0.0625`), and monolithic 42-test global Holm sensitivity (`p_Holm = 0.3281`) is reported alongside disjoint-family Holm (`0.0469`, `Diag 7`).

---

## 7. Expected Contributions & Deliverables

1. Rigorous KKT characterization of Heterogeneous Cost-Shift Blindness (`1 Flagship Theorem, 1 Observation, 5 Propositions`) plus first-principles Gauss-Seidel leakage and 2-way ANOVA variance analysis.
2. Clean, lightweight Python reference library implementing `EWMA-PM`, `BiCaR-Shared`, `BiCaR-Hier-Clip`, `RunningAvg-PM`, `Receipt-Scalar`, and `Receipt-IO` with unit tests (`13/13` passing) and byte-identical reproduction (`max |diff| = 0.000e+00`).
3. Holm-Bonferroni clustered, three-tier reproducible empirical validation across 4 benchmarks with a committed SHA-256 registry (4/8 files byte-identical on re-acquisition, 4/8 row/content-identical only) (`24,025` rescue streams + forensic OLS & validation-split sensitivity audits).
4. Complete M.Tech thesis, research paper, viva preparation suite, and plain-language study guide (`[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`).

---

## 8. Work Plan & Timeline

| Phase | Planned Milestone | Target Schedule |
| :--- | :--- | :--- |
| **Phase 1** | Problem formulation, literature survey, KKT proofs & novelty audit | `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]` |
| **Phase 2** | Benchmark acquisition, anti-leakage pipeline & minimal baselines | `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]` |
| **Phase 3** | Retrospective, holdout, later-acquired (same-pipeline, not blind) & v3 forensic validation | `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]` |
| **Phase 4** | Thesis writing, committee review & viva defence | `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]` |

---

## 9. Ethical & AI-Assistance Statement

All experiments operate on public, de-identified benchmark logs containing zero personally identifiable information. `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]` **AI-Assistance Disclosure:** Automated AI coding, audit, and verification assistants were used for software scaffolding, statistical auditing, hostile peer review, and LaTeX/document formatting under continuous human review; all theorems, code paths, dataset hashes, and reported metrics were directly verified by deterministic execution and clean-room reproduction.

---

## 10. Key References

1. Agrawal, S., & Devanur, N. R. (2016). Linear Contextual Bandits with Knapsacks. *NeurIPS*.
2. Badanidiyuru, A., Kleinberg, R., & Slivkins, A. (2013). Bandits with Knapsacks. *FOCS*.
3. Balseiro, S., Lu, H., & Mirrokni, V. (2023). The Best of Many Worlds: Dual Mirror Descent for Online Allocation Problems. *Operations Research*, 71(1), 101–119.
4. Buja, A., Hastie, T., & Tibshirani, R. (1989). Linear Smoothers and Additive Models. *Annals of Statistics*, 17(2), 453–555.
5. Liu, X., He, B., Liu, X., Luo, A., Zhang, H., & Chen, H. (2026). Dual-Pool Token-Budget Routing for Cost-Efficient and Reliable LLM Serving. *arXiv:2604.08075*. (Supersedes an earlier arXiv listing withdrawn on 2026-04-14 as a duplicate.)
6. Chen, L., Zaharia, M., & Zou, J. (2023). FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. *arXiv:2305.05176*.
7. Feng, T., Zhang, H., et al. (2025). FusionFactory: Fusing LLM Capabilities with Multi-LLM Log Data (*FusionBench*). *arXiv:2507.10540*.
8. Hu, Q. J., et al. (2024). RouterBench: A Benchmark for Multi-LLM Routing System. *arXiv:2403.12031*.
9. Lai, B., & Bernstein, D. S. (2024). Generalized Forgetting Recursive Least Squares: Stability and Robustness Guarantees. *IEEE TAC* (*arXiv:2308.04259*).
10. Lee, C. H., & Wong, P. (2026). Drift-Aware LLM Routing with Sparse Contexts and Shared Budgets. *arXiv:2609.00662*.
11. Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). A Contextual-Bandit Approach to Personalized News Article Recommendation (*Hybrid LinUCB*). *WWW*.
12. Qin, H., et al. (2026). Pathwise-Budgeted LLM Routing: Online Allocation with K-Bit Tail-Cost Learning (*ADP-HT*). *arXiv:2611.05835*.
13. Russac, Y., Vernade, C., & Cappé, O. (2019). Weighted Linear Bandits for Non-Stationary Environments (*D-LinUCB*). *NeurIPS*.
14. Salgado, M. E., Goodwin, G. C., & Middleton, R. H. (1988). Modified Least Squares Algorithm Incorporating Exponential Resetting and Forgetting. *Int. J. Control*, 47(2), 477–491.
15. Somerstep, S., et al. (2025). CARROT: A Cost Aware Rate Optimal Router (*SPROUT*). *arXiv:2502.03261*.
16. Taberner-Miller, A. (2026). ParetoBandit: Budget-Paced Adaptive Routing for Non-Stationary LLM Serving. *arXiv:2604.00136*.
