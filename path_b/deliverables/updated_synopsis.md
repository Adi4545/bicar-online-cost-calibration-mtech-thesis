# M.Tech Research Synopsis

## Title
**Online Cost Calibration for Budget-Constrained Multi-LLM Routing: Theoretical Guarantees, Regime Boundaries, and Empirical Trade-Offs Under Price Drift and Domain Shift**

**Candidate Name:** `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`  
**Roll Number / Registration ID:** `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`  
**Programme & Department:** `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]` (M.Tech Computer Science & Engineering / Artificial Intelligence)  
**Supervisor:** `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`  
**Co-Supervisor (if applicable):** `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`  
**Institution:** `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`  
**Submission Date:** `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`  
*(Draft Prepared for Research Progress Committee Review)*

---

## 1. Introduction and Research Motivation

Modern Large Language Model (LLM) serving gateways dispatch incoming queries across heterogeneous portfolios of open-weight endpoints, mid-tier chat models, and long-reasoning models whose per-query API costs span more than two orders of magnitude (`72x` in `RouterBench`, `119x` in `SPROUT-o3mini`, `205x` in `FusionBench`, and `352.5x` in `AutoBench-2026-10`). Maximizing response quality under a cumulative operational dollar budget requires adaptive model selection across changing workloads and provider pricing schedules.

Existing budget-constrained routing approaches face two practical deployment barriers:
1. **Static Offline Calibration Fragility:** Offline routers fix a scalar quality–cost trade-off parameter $\lambda$ on historical validation logs. When prompt structures shift (such as few-shot wrapping or out-of-distribution task lengths) or API providers revise token prices, frozen multipliers rapidly exhaust budgets and collapse into cheapest-model fallback on `27.2%–40.6%` of queries.
2. **Unavailability of Online Quality Labels:** Online Bandits with Knapsacks and dual mirror-descent pacers adapt $\lambda_t$ dynamically, yet assume ground-truth quality, reward, or user-satisfaction feedback $y_t$ arrives after every call. In multi-tenant serving gateways, online correctness labels are rarely available without expensive LLM judges, whereas **every API completion deterministically returns exact token usage and the realized dollar invoice $c_t$**.

Running standard primal–dual, exponential moving average (EMA), or pathwise budget pacers purely from spend residuals $c_t - b$ exposes them to **Heterogeneous Cost-Shift Blindness**: a scalar shadow price $\lambda_t$ absorbs globally uniform cost scaling, but fails whenever realized-to-predicted billing ratios $\rho_m(x) = c_m(x)/\hat{c}_m(x)$ vary across models, domains (`0.29x–12.03x`), or unannounced provider tariff changes.

---

## 2. Problem Statement

Given $M \ge 2$ candidate LLMs, frozen offline predictors $(\hat{q}_m(x), \hat{c}_m(x))$, a cumulative dollar budget $B = Tb$, and an online sequence of prompts $(x_1, \dots, x_T)$ arriving without online quality feedback $y_t$:

1. Characterize mathematically when label-free scalar pacing achieves zero asymptotic Karush–Kuhn–Tucker (KKT) regret versus when heterogeneous multiplicative cost shifts induce irreducible regret, cross-slice starvation, long-horizon estimator instability, and heavy-tailed budget breaches.
2. Design and benchmark lightweight, strictly receipt-only online billing calibrators—comparing per-model scalar smoothing (`EWMA-PM`), shared contextual ridge (`BiCaR-Shared`), regularized recursive least squares (`EFRA-Shared`), token-receipt trackers (`Receipt-Scalar`, `Receipt-IO`), decoupled mixture wrappers, and selective stale-arm probing—to establish exact regime boundaries, failure modes, and runtime trade-offs.

---

## 3. Literature Gap Summary

- **Offline Cost-Aware Routers** (*FrugalGPT*, *AutoMix*, *Hybrid LLM*, *RouteLLM*, *CARROT*, *OmniRouter*, *EquiRouter*, *FusionBench*) freeze cost predictors and multipliers before deployment and lack closed-loop online billing adaptation.
- **Label-Free Consensus and Uncertainty Routers** (*Smoothie*, *CP-Router*, *RACER*, *UCCI*, *CopRoute*, *MARC*) focus on multi-model consensus or offline risk guarantees rather than cumulative dollar pacing; concurrent *Dual-Pool Token-Budget Routing* (Liu et al., 2026, `arXiv:2604.08075`) uses online per-category EMA token calibration for vLLM KV-cache pools without cumulative knapsack KKT theory or cross-backbone regime boundaries.
- **Online Budget-Paced Bandits** (*PILOT*, *BaRP*, *ParetoBandit*, *DR-Sparse*, *WISERouter*, *ADP-HT*, *SLARouter*) assume online correctness, preference, or shadow-audit quality labels $y_t$, leaving the strictly quality-label-free receipt-only billing-calibration regime and its regime boundaries open.

---

## 4. Preliminary Findings and Benchmark Infrastructure

Prior to submitting this synopsis, foundational theoretical derivations, a reproducible multi-benchmark evaluation harness, and preliminary empirical studies have been constructed and verified across **five public multi-LLM benchmarks** (`SPROUT-o3mini`, `RouterBench` 0-shot/5-shot, `FusionBench` train and zero-overlap `partial_test`, `AutoBench-2026-10`, and `LLMRouter-QA-Bench` spanning single-hop `nq`/`popqa` and multi-hop `bamboogle`/`musique`) with strict prompt-hash and 200-character-prefix zero-overlap checks and deterministic clean-room parity (`max|diff| <= 2.22e-16`). These preliminary investigations established four key insights and three important negative lessons that directly shape the proposed five-month research plan:

1. **KKT Dichotomy and Prototype Baseline Infrastructure:** Preliminary analysis formalized the distinction between uniform scalar invariance (Observation 1) and heterogeneous KKT impossibility (Theorem 1), alongside cross-slice misallocation, oscillation concavity loss, discounted-Gram stability, and ex-ante hard-cap impossibility (Propositions 1–5). On external `LLMRouter-QA-Bench` tariff shocks (`Ridge`, `n=8` regimes), per-model `EWMA-PM` yields `+3.76 pp` over uncalibrated primal–dual pacing (`p_holm_family = 0.0469`), rising above `+13.5 pp` on single-model price cuts and multi-provider revisions; on held-out non-development linear-backbone domain shifts (`SPROUT` and `RouterBench` mixed LODO), `BiCaR-Shared` achieves `+0.435 pp` (`8/10` wins, `p = 0.0488`), and `EFRA-Shared` (Salgado et al., 1988) demonstrates strong dormant-feature stability at `T = 5,000` (`0.6399` vs. `BiCaR-Shared` `0.6342`).
2. **Negative Lesson 1 — Hierarchical Gauss–Seidel Coupling Pathology:** Preliminary coupling of shared contextual and per-model updates inside `BiCaR-Hier-Clip` degraded tariff-shock accuracy (`1/9` shock model wins vs. `EWMA-PM`, `p = 0.0117`) due to closed-form shared-intercept leakage ($w_{\text{sh}}^* \approx 0.4335\,p_1\Delta$) and `3.40x` slower half-life forgetting.
3. **Negative Lesson 2 — Limits of Decoupled `Fixed-Share` Mixtures:** Decoupling `EWMA-PM` and `BiCaR-Shared` via per-model `Fixed-Share` (`Agg-FS-PerModel`) removes Gauss–Seidel coupling and passes 33-test global Holm control against uncalibrated `PD-Base` on fresh external benchmarks (`p_holm_global = 0.0481`; zero-parameter `Agg-Equal-Log` achieves `p_holm_global = 0.0268`). However, `Agg-FS-PerModel` fails to significantly beat `EWMA-PM` head-to-head (`p = 0.9674` on fresh benchmarks; `p = 0.9219` on price/combined shifts), statistically trails `BiCaR-Shared` on non-development linear mixed LODO (`-0.109 pp`, `p = 0.0488`), and adds `9.33x` step-level controller latency (`0.664 ms/q` vs. `0.071 ms/q`).
4. **Negative Lesson 3 — Non-Cut Tax of Stale-Arm Probing, QA-LODO Null, and Tail Risk:** Preliminary budget-aware stale-arm exploration improved synthetic rare-arm cut discovery on development splits, yet degraded out-of-sample routing on mixed LODO (`-0.130 pp`, `p = 0.0273`), `4/4` matched-spend Pareto curves, and fresh price-cut discovery delay (`323.0` vs. `306.9` steps). Additionally, fresh QA-LODO (`LLMRouter-QA`) remains near `0.00 pp` despite `+4.7` to `+5.7 pp` oracle headroom, token-receipt trackers (`Receipt-Scalar`, `Receipt-IO`) outperform log-bill calibrators when token counts are exposed (`0.8388` vs. `0.8376`), and heavy-tailed reasoning models (`AutoBench-2026-10`) cause `1.37x` worst-case budget overruns and negative within-model cost–quality correlation (`19/20` models).

---

## 5. Research Objectives

1. **Formalize Non-Stationary Calibration and Receipt-Rate Theory:** Extend the KKT framework with regularized recursive least-squares (`EFRA-Shared`) and explicit token-receipt (`Receipt-Scalar` / `Receipt-IO`) formulations to explain why domain-shift transfer succeeds on code/chat benchmarks yet fails on fresh QA corpora.
2. **Design Regime-Aware Selection and Heavy-Tail Budget Guardrails:** Replace unconditional `Fixed-Share` mixtures with lightweight regime detection or bounded `Agg-Equal-Log` fallbacks, and pair routing pacers with quantile/token-cap (`max_tokens`) guardrails to contain heavy-tail reasoning overruns below `1.05x`.
3. **Investigate Selective Exploration and Receipt-Aware Calibration:** Study why naive staleness probing incurs non-cut quality loss and test hypothesis-driven conditional triggers (e.g., dual-drift or shadow-price spike gating) alongside direct input/output token-rate calibration.
4. **Complete Cross-Benchmark Evaluation and Latency Optimization:** Vectorize online estimator loops, run full matched-spend Pareto and clustered Holm-Bonferroni evaluations across all five benchmarks (including `Receipt-Scalar`/`Receipt-IO` parity on `FusionBench partial_test`), and verify end-to-end single-thread throughput.

---

## 6. Five-Month Research Plan

| Timeline | Planned Milestone & Deliverables |
|---|---|
| **Month 1** | **Theory Consolidation & Baseline Extensions:** Finalize formal proofs connecting KKT regret, Gauss–Seidel leakage, `EFRA-Shared` covariance bounds, and input/output token-receipt estimation (`Receipt-Scalar`, `Receipt-IO`); establish why 8-dim SVD context fails on fresh QA-LODO. |
| **Month 2** | **Regime-Aware Switching & Tail-Risk Guardrails:** Develop and test lightweight drift-triggered switching between `EWMA-PM` and `BiCaR-Shared` (comparing against zero-parameter `Agg-Equal-Log`), and implement quantile-calibrated / `max_tokens` budget guardrails to reduce `AutoBench-2026-10` tail breaches (`1.37x` $\to \le 1.05x$). |
| **Month 3** | **Conditional Probing & Receipt-Rate Calibration:** Diagnose when stale-arm probing is net-positive versus net-harmful; design a conditional probe trigger gated by dual shadow-price surges rather than fixed staleness thresholds, and integrate `Receipt-Scalar`/`Receipt-IO` parity across all token-exposing benchmarks. |
| **Month 4** | **Comprehensive Validation, Vectorization & Reproducibility:** Vectorize online matrix/per-model state updates to eliminate `9.33x` mixture step overhead; execute full matched-spend Pareto sweeps, clustered Holm-Bonferroni multiplicity audits, and clean-room reproduction checks across all five benchmarks. |
| **Month 5** | **Dissertation Writing & Viva Defence:** Draft the complete M.Tech dissertation integrating theoretical foundations, regime-boundary maps, negative falsifications, and guardrail evaluations; prepare presentation slides, reproducibility artifacts, and final viva defence. |

---

## 7. Expected Contributions

1. A rigorous mathematical and empirical characterization of Heterogeneous Cost-Shift Blindness in 100% label-free budgeted multi-LLM routing, establishing exact conditions under which scalar pacing, hierarchical coupling, contextual ridge, and per-model EWMA succeed or fail.
2. A zero-leakage, multi-benchmark reproducible evaluation suite spanning five public benchmarks (`SPROUT-o3mini`, `RouterBench`, `FusionBench`, `AutoBench-2026-10`, and `LLMRouter-QA-Bench`) with matched-spend Pareto and clustered Holm-Bonferroni statistical verification.
3. Practical, latency-benchmarked deployment guidelines combining `EWMA-PM`, `BiCaR-Shared`, `EFRA-Shared`, `Receipt-IO`, bounded convenience mixtures (`Agg-Equal-Log`), and heavy-tail budget guardrails.

---

## 8. Ethical and AI-Assistance Disclosure

All experiments operate exclusively on public, de-identified benchmark logs containing zero personally identifiable information. `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]` Automated coding and audit assistants may be used for software scaffolding, statistical verification, and manuscript formatting under continuous human supervision; all mathematical proofs, code paths, dataset integrity checks, and reported metrics are verified directly through deterministic execution.

---

## 9. Key References

1. Agrawal, S., & Devanur, N. R. (2016). Linear Contextual Bandits with Knapsacks. *NeurIPS*.
2. Badanidiyuru, A., Kleinberg, R., & Slivkins, A. (2013). Bandits with Knapsacks. *FOCS*.
3. Balseiro, S., Lu, H., & Mirrokni, V. (2023). The Best of Many Worlds: Dual Mirror Descent for Online Allocation Problems. *Operations Research*, 71(1), 101–119.
4. Cesa-Bianchi, N., & Lugosi, G. (2006). *Prediction, Learning, and Games*. Cambridge University Press.
5. Feng, T., Zhang, H., et al. (2026). FusionFactory: Fusing LLM Capabilities with Multi-LLM Log Data (*FusionBench*). *TMLR* (`arXiv:2507.10540`).
6. Freund, Y., & Schapire, R. E. (1997). A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting (*Hedge*). *JCSS*, 55(1), 119–139.
7. Garivier, A., & Moulines, E. (2011). On Upper-Confidence Bound Policies for Switching Bandit Problems. *ALT*.
8. Guha, N., Chen, M. F., Chow, T., Khare, I. S., & Ré, C. (2024). Smoothie: Label Free Language Model Routing. *NeurIPS* (`arXiv:2412.04692`).
9. Herbster, M., & Warmuth, M. K. (1998). Tracking the Best Expert (*Fixed-Share*). *Machine Learning*, 32(2), 151–178.
10. Hu, Q. J., et al. (2024). RouterBench: A Benchmark for Multi-LLM Routing System. `arXiv:2403.12031`.
11. Lai, B., & Bernstein, D. S. (2024). Generalized Forgetting Recursive Least Squares: Stability and Robustness Guarantees. *IEEE TAC* (`arXiv:2308.04259`).
12. Lee, C. H., & Wong, P. (2026). Drift-Aware LLM Routing with Sparse Contexts and Shared Budgets (*DR-Sparse*). `arXiv:2609.00662`.
13. Liu, X., He, B., Liu, X., Luo, A., Zhang, H., & Chen, H. (2026). Dual-Pool Token-Budget Routing for Cost-Efficient and Reliable LLM Serving. `arXiv:2604.08075`.
14. Panda, P., et al. (2025). Adaptive LLM Routing under Budget Constraints (*PILOT*). *EMNLP Findings* (`arXiv:2508.21141`).
15. Qin, H., Yu, S. H., Zhang, Y., & Zhang, Z.-H. (2026). Pathwise-Budgeted LLM Routing: Online Allocation with K-Bit Tail-Cost Learning (*ADP-HT*). `arXiv:2611.05835`.
16. Russac, Y., Vernade, C., & Cappé, O. (2019). Weighted Linear Bandits for Non-Stationary Environments (*D-LinUCB*). *NeurIPS*.
17. Salgado, M. E., Goodwin, G. C., & Middleton, R. H. (1988). Modified Least Squares Algorithm Incorporating Exponential Resetting and Forgetting (*EFRA*). *Int. J. Control*, 47(2), 477–491.
18. Somerstep, S., et al. (2025). CARROT: A Cost Aware Rate Optimal Router (*SPROUT*). `arXiv:2502.03261`.
19. Taberner-Miller, A. (2026). ParetoBandit: Budget-Paced Adaptive Routing for Non-Stationary LLM Serving. `arXiv:2604.00136`.
