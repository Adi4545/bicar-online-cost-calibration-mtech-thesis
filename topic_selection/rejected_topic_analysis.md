# Rejected Topic & Falsified Pilot Post-Mortem Analysis

**Purpose:** Full scientific transparency record documenting **every** candidate direction eliminated across Stages A–E (literature & mathematical destruction) and **every** hypothesis empirically falsified during Stage F real-data pilots (`F4`, `OSPR`, `UCH` portfolio pruning) before converging on our final frozen thesis **`BiCaR`** (*Heterogeneous Cost-Shift Blindness in Label-Free Online Multi-LLM Routing: KKT Theory and Hierarchical Online Billing Calibration*).

---

## 1. Stage A–D Broad Screening Eliminations (`186 → 8`)

In Stage A, `8` parallel autonomous `research` subagents (`A01`–`A08` in `state/agent_registry.json`) scanned 8 orthogonal modern AI frontiers and harvested `186` search-verified 2024–2026 candidate questions:
- `A01` Embeddings & Retrieval Geometry (`22` candidates)
- `A02` Uncertainty Quantification & Conformal Prediction (`24` candidates)
- `A03` LLM Evaluation, Judges & Leaderboards (`24` candidates)
- `A04` Data-Centric AI, Label Noise & Data Valuation (`24` candidates)
- `A05` Explainable AI, Recourse & Spurious Correlations (`22` candidates)
- `A06` Graph AI, Heterophily & Link Prediction (`24` candidates)
- `A07` Time-Series Forecasting, Anomaly Detection & Drift (`22` candidates)
- `A08` LLM Routing, Cascades, Efficiency & Mechanics (`24` candidates)

**`178` candidates were eliminated in Stages B–D** for one or more hard disqualifiers:
1. **Local Compute Infeasibility:** Required multi-GPU LLM fine-tuning, large vision/diffusion sweeps, or PyTorch/CUDA stacks unavailable on our verified local Apple M1 (8 GB RAM, CPU-only Python environment in `state/capability_report.json`).
2. **Pre-Emption by 2024–2026 Prior Art:** Already solved cleanly in recent ICLR/ICML/NeurIPS/ACL 2024–2026 publications.
3. **Synthetic-Only or Unavailable Data:** Lacked reproducible, open-licensed real-world benchmark datasets.
4. **Workspace Isolation Violation:** Any overlap with the unrelated prior workspace `omega_research/` (`CalibCard-EB` tabular clinical scorecards) was excluded outright.

The top `8` surviving cross-frontier finalists (`F1`–`F8`) advanced to independent hostile novelty destruction in Stage E.

---

## 2. Stage E Destroyed Finalists (`F1`, `F3`, `F6`, `F7`)

Four Tier-S opposition subagents (`A13`–`A16` in `state/agent_registry.json`) independently attacked all 8 finalists against live 2024–2026 literature. Four finalists were **outright destroyed** (`topic_selection/scoring_matrix.csv`):

| Finalist | Frontier | Weighted Score | Verdict | Fatal Mathematical, Data, or Prior-Art Killers |
|---|---|---:|---|---|
| **`F1`** | Frontier 3 (LLM Evaluation) | `69.05` | **`DESTROYED`** | **Triple kill:** (1) Ties, non-transitivity, and pairwise robustness on Chatbot Arena were saturated by 2025–2026 work (`Ameli ICLR 2025`, `P2L 2502.14855`, `Min ICML 2025`, `Xu ICML 2025`, plus 2026 robustness audits); (2) the `both_bad` tie class is absent in `arena-55k` and `mt_bench`; (3) logistic loss already has a bounded gradient $|\ell'| \le 1$, making a "convex Huber Bradley-Terry" estimator mathematically invalid and blind to close-gap vote rigging. |
| **`F3`** | Frontier 3 (LLM Evaluation) | `68.60` | **`DESTROYED`** | **Saturated + tautological benchmarks:** Style-correctness inversion and surface shortcuts were already established at scale (`RM-Bench` ICLR 2025 Oral reporting 46.6% inversion, `SOS-Bench` ICLR 2025, LMSYS Style Control, `PolyJudge` ACL 2026, `BiasScope` ICLR 2026, `Rubric Artifacts` EMNLP 2026); `JudgeBench` (~1-token length matched) and `RewardBench chat-hard` (synthetic LLMBar) introduce evaluation tautologies where nonlinear debiasing absorbs genuine substance. |
| **`F7`** | Frontier 7 (Time Series) | `67.62` | **`DESTROYED`** | **Strictly dominated + cold-start mathematical flaw:** Change-point drift-reset adaptive conformal inference is strictly dominated by `CREST` (2026 e-process restarts), `CPTC` (NeurIPS 2025), `Conformal PID` (NeurIPS 2023), `SAOCP` (ICML 2023), `DtACI` (JMLR 2024), and `Betting` (ICML 2025); furthermore, hard window resets trigger an infinite-width $[-\infty, +\infty]$ cold-start blackout whenever $n < 1/\alpha$ and break under $H$-step delayed-label horizons. |
| **`F6`** | Frontier 7 (Time Series) | `66.65` | **`DESTROYED`** | **Completely scooped + confounded metric comparison:** TSAD metric ranking reversals (`VUS-PR` vs. `Balanced PA`) were saturated by `LARM/ALARM` (AISTATS 2026: 37 metrics × 18 axioms), `Lyu` (Jul 2026: 12 post-PA metrics across UCR/SMD/NAB/MSL/SMAP/PSM), `AutoVUS` (Nov 2026), `CCE/RankEval` (2025), and `PATE` (KDD 2024); `Balanced PA` is workshop-only and confounds threshold-dependent scores with threshold-free AUC metrics. |

---

## 3. Stage E/G Rescoped-but-Rejected Finalists (`F5`, `F8`)

Two finalists survived destruction only under narrow rescoping but lost decisively in Stage G multi-criteria scoring (`topic_selection/scoring_matrix.csv`):
- **`F8` (Frontier 5 — XAI & Robustness, Clean-Minority vs. Noisy-Majority Coreset Pruning Identifiability, `74.88 / 100`):** Approximately 80% pre-empted as pitched (`Moderate Coreset` ICLR 2023, `CCS` ICLR 2023, `Dharmasiri` NeurIPS 2025, `TCSL-CS` UAI 2026, `POTER` NeurIPS 2026, and `Liu & Han` Sep 2026 compute audit). Surviving narrow rescope required expensive 4D neural training sweeps poorly suited to CPU-only local reproduction.
- **`F5` (Frontier 6 — Graph AI, 3-Way `SpotTarget` × `LOHO-HeaRT` × Degree-Corrected Link Prediction, `72.18 / 100`):** Heavily crowded by `HeaRT` (NeurIPS 2023), `SpotTarget` (WSDM 2024), `Revisiting LP` (ICLR 2024), `HL-GNN` (KDD 2024), and `Implicit Degree Bias` (ICML 2025). Required heavy OGB GNN4LP training runs with narrow viva novelty margin.

---

## 4. Stage F Real-Pilot Elimination of Runner-Up `F4` (Pilot 2)

- **Candidate:** Rescoped **`F4`** (*Weight-Cancellation Value Inflation in Weighted kNN Data Shapley*, Stage G score `77.35 / 100`).
- **Stage E Hypothesis:** While `WKNN-Shapley`, `DkNN-SV` (NeurIPS 2025), and `Ratio-WKNN` covered exact algorithms (and a single $O(N\log N)$ unified recursion proved #P-hard false), a subtle mathematical phenomenon remained: small-coalition ($|S|=1$) weight cancellation inflated Shapley values (`+1` vs. `+1/K`) in Weighted kNN Shapley.
- **Stage F Pilot 2 Decisive Falsification:** When directly stress-tested against May 2026 **Weighted kNN Banzhaf (`arXiv:2605.21033`)**, Pilot 2 empirically confirmed that Weighted kNN Banzhaf **already eliminated small-coalition value inflation (`0/3` inflation events; AUROC `1.000`)**. With the core mathematical phenomenon already neutralized by 2026 literature and remaining #P-hard 3D DP complexity degrading implementation and viva defensibility, `F4` was **permanently rejected**.

---

## 5. Stage F Real-Pilot Falsification Within Winning Frontier `F2` (Pilot 1 — Crucial Scientific Integrity!)

Our highest-scoring Stage G frontier (**`F2`: Label-Free Online Budget-Paced Multi-LLM Routing**) underwent rigorous dev-only empirical testing before any confirmatory test split was touched (`results/metrics/stage_f_pilot.json` and the 11-domain LODO dev diagnostic). **Two initially appealing mechanisms were honestly FALSIFIED by real data and rejected:**

### 5.1 Falsified Mechanism A: Flat-Prior OOD Quality Shrinkage (`OSPR`)
- **Initial Hypothesis:** Under OOD prompt bursts, zero-mean inflated epistemic error variance in $\hat{\Delta}_m(x)$ creates a multi-model Winner's Curse that drives up the shared shadow price $\lambda_t$ and starves ID queries; smoothly shrinking OOD quality gains toward a flat training prior ($\alpha(x) = \frac{1}{1+\tau z_{\text{OOD}}}$) would cure the hijacking.
- **Observed Stage F Pilot Evidence (`results/metrics/stage_f_pilot.json`):**
  - On `SPROUT-o3mini` (`pilot_ood_domain = MuSR`), quality $R^2$ collapsed from `0.2242` (ID) to `-0.7058` (OOD) and gain-error standard deviation jumped from `0.3287` to `0.5928`, **yet** `ood_overspend_ratio` was only `0.282x–0.503x` (OOD queries spent *less* than ID at $\lambda_0$, not more!), and `OSPR` variants (`ospr_prior_t1`, `ospr_prior_t3`, `ospr_zero_t2`, `ospr_gate`) did not outperform `EMA-Pacer` or `Pathwise-Pacer` (e.g., at $b=0.15$ `ood_front_burst`: `pd_base = 0.7248`, `ospr_prior_t1 = 0.7330`, vs. `ema_pacer = 0.7697`, `pathwise = 0.7625`; at $b=0.30$ `mixed_uniform`: `pd_base = 0.7941`, `ospr_prior_t1 = 0.7910`, `ema_pacer = 0.8081`).
  - On `RouterBench-0shot` (`pilot_ood_domain = ARC-Challenge`), $R^2$ similarly dropped from `0.3179` to `-0.4825`, yet `ood_overspend_ratio` was `0.286x–0.742x` and `OSPR` was flat or negative relative to base pacers (`b=0.30` `ood_front_burst`: `pd_base = 0.6647`, `ospr_prior_t1 = 0.6625`, `pathwise = 0.7116`).
- **Expanded 9-Domain LODO Dev Falsification:** Testing flat-prior `OSPR` across 9 real LODO domains decisively **falsified** it on **6 of 9 domains**:
  - **`MBPP`: `-11.0%`**
  - **`GPQA`: `-3.8%`**
  - **`RAGBench`: `-2.3%`**
  - **`Enterprise-NLP`: `-1.3%`**
  - **`MMLU-Pro`: `-0.7%`**
  - **`MATH`: `-0.6%`**
- **Root Scientific Cause:** Even when OOD regression $R^2 < 0$ (poor level calibration), frozen quality predictors **retain meaningful cross-domain rank ordering** (identifying which prompts are hard vs. easy and which models excel relatively). Shrinking predictions toward a flat global prior erases this surviving rank signal and severely harms accuracy.

### 5.2 Falsified Mechanism B: Global Upper-Convex-Hull (UCH) Portfolio Pruning
- **Initial Hypothesis:** Pruning models that sit below the global training-set Upper Convex Hull of mean quality vs. mean cost could suppress Winner's Curse misrouting without needing online labels.
- **Observed Stage F Dev Falsification:** Global UCH pruning suffered catastrophic degradation (**`-18.9%` on `MBPP`**) because models that appear globally sub-optimal on average across ID domains can still hold decisive local specialization advantages on specific unseen domains (such as coding tasks).

---

## 6. How Falsification Unlocked the Winning Mechanism (`BiCaR`)

Refusing to rationalize away the `OSPR` and `UCH` failures led directly to our **11-domain LODO regret waterfall diagnostic**, which separated quality-prediction error from ex-ante cost-prediction error and uncovered the true dominant label-free mechanism:
- Realized-to-predicted cost multipliers $\rho_m(x) = c_m(x) / \hat{c}_m(x)$ shift **heterogeneously from `0.29x` to `6.94x`** across domains and models (plus mid-stream `3x–5x` provider API price shocks).
- Unlike quality $y_t$ (unobserved online), realized dollar cost $c_t$ is **100% observed online** on every API call.
- That single diagnostic pivot produced **`BiCaR`**—unifying KKT Uniform-Shift Invariance vs. Heterogeneous Impossibility (Theorems 1a–1b), ID Starvation & Concave Jensen Loss (Theorems 2a–2b), and Bounded-Gram Hierarchical Online Billing Calibration (Theorem 3), while explicitly preserving the falsified `OSPR` finding alongside the latent reasoning-token boundary as **`H5_NEGATIVE_BOUNDARY`** in `state/hypothesis_registry.json`.
