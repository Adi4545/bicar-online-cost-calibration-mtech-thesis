# Scientific Literature Audit & Ruthless Novelty Destruction Matrix (`omega_inf_v4`)

**Role:** Literature, Novelty Destruction, Historical Pricing & Dataset Provenance Critic (Div G Roles 31, 32, 35)  
**Audit Date:** `2026-11-27`  
**Workspace:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute` (branch `omega-absolute-v4`)  
**Citation Hygiene Enforcement:**  
- **Canonical Citation:** Xunzhuo Liu, Bowei He, Xue Liu, Andy Luo, Haichen Zhang, and Huamin Chen (2026), *"Dual-Pool Token-Budget Routing for Cost-Efficient and Reliable LLM Serving"*, `arXiv:2604.08075`.  
- **Strictly Forbidden:** `arXiv:2604.09613` (withdrawn 2026-04-14 as a duplicate; flagged in [citation_forensics_audit.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/literature/citation_forensics_audit.md) and [novelty_investigation_matrix_v3.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/novelty_investigation_matrix_v3.md); note that `REF070` in `literature/literature_registry.csv` still carries the legacy `2604.09613` ID and must never be cited).  
- **Quarantined Registry Collisions (Never Cite):** `REF029` (`1902.07573`), `REF034` (`10.1287/mnsc.2022.4357`), and `REF037` (`10.1016/j.jmva.2003.08.002`) from `literature/literature_registry.csv`, plus `REF030` (`2002.10118`, valid only for ReLU calibration, never online allocation).

---

## 1. Access & Verification Transparency Disclosure (Full-Text vs. Abstract-Only vs. Metadata-Only)

Every citation below is explicitly tagged with its **actual verification tier** observed in this repository and live `search_web` checks in this session. Paywalled publisher full-text PDFs were **not** downloaded or read and are never claimed as full-text read.

| Tier Tag | Meaning & Scope |
|---|---|
| `SOURCED_ARXIV_ABSTRACT` | Metadata and verbatim abstract verified via `export.arxiv.org` in `literature/literature_registry.csv` and cross-checked via `search_web` in this session. |
| `SEARCH_WEB_SUMMARY` | Core claims, identifiers, authors, and venues verified via `search_web` summaries in this session (abstract/landing-page level, not full-text PDF). |
| `BIB_METADATA_DOI` | Bibliographic metadata and DOI verified via Crossref / OpenAlex in `literature/literature_registry.csv` and/or `search_web`; full-text equations not directly inspected. |
| `REPO_CODE_INSPECTED` | Directly read in full inside the local repository (`omega_inf_v3/`, `omega_inf_v4/`, `src/`). |

---

## 2. Systematic Audit of All 17 Section 31 Literature Domains

### Domain 1: Horizon-Dependent Primal-Dual Pacing ($c/\sqrt{T}$) & Bandits with Knapsacks
- **Badanidiyuru, Kleinberg & Slivkins (2013, FOCS / 2018 JACM)** — *"Bandits with Knapsacks"*, `arXiv:1305.2545` [`SOURCED_ARXIV_ABSTRACT`]. Foundational BwK formulation proving $\tilde{O}(\sqrt{\mathrm{OPT}})$ / $O(\sqrt{T})$ scaling under global budget constraints.
- **Agrawal & Devanur (2014, EC / 2019 Math. Oper. Res.)** — *"Bandits with Concave Rewards and Convex Knapsacks"*, `arXiv:1402.5758` [`SEARCH_WEB_SUMMARY`]; **Agrawal & Devanur (2016, NeurIPS)** — *"Linear Contextual Bandits with Knapsacks"*, `arXiv:1507.06738` [`SEARCH_WEB_SUMMARY`]. Establishes primal-dual / UCB algorithms with $O(\sqrt{T})$ regret via dual pacing steps scaled inversely with $\sqrt{T}$ (or $B/\sqrt{T}$).
- **Balseiro, Lu & Mirrokni (2023, *Operations Research*, 71(1), 101–119)** — *"The Best of Many Worlds: Dual Mirror Descent for Online Allocation Problems"*, `DOI: 10.1287/opre.2021.2242`, `arXiv:2002.10421` [`SEARCH_WEB_SUMMARY`]. Canonical primal-dual online allocation analysis proving $O(\sqrt{T})$ regret across stochastic i.i.d. and adversarial inputs using mirror-descent step sizes $\eta \propto 1/\sqrt{T}$. *(Warning: `literature_registry.csv` `REF034` and `REF029` are wrong DOIs/arXiv IDs; use `DOI: 10.1287/opre.2021.2242` / `arXiv:2002.10421` exclusively.)*
- **Liu, Jiang & Li (2022, NeurIPS)** — *"Non-Stationary Bandits with Knapsacks"*, `DOI: 10.52202/068431-1202` [`BIB_METADATA_DOI`]; **Immorlica et al. (2022, JACM)** — *"Adversarial Bandits with Knapsacks"*, `DOI: 10.1145/3557045` [`BIB_METADATA_DOI`]; **Lucier et al. (2024, COLT)** — *"Autobidders with Budget and ROI Constraints"*, `arXiv:2301.13306` [`BIB_METADATA_DOI`].
- **Verdict for `v4`:** Scaling dual step size as $\eta(T) = c/\sqrt{T}$ is **textbook primal-dual theory** (`Agrawal & Devanur 2014/2016`, `Balseiro et al. 2023`), **not** a new optimization algorithm.

### Domain 2: Anytime Learning Rates ($c/\sqrt{t + t_0}$) in Online Convex Optimization
- **Zinkevich (2003, ICML)** — *"Online Convex Programming and Generalized Infinitesimal Gradient Ascent"* [`SEARCH_WEB_SUMMARY`]. Proved greedy online projection achieves $O(\sqrt{T})$ regret with constant $\eta = c/\sqrt{T}$ when horizon $T$ is known, and **anytime** $O(\sqrt{T})$ regret with decaying $\eta_t = c/\sqrt{t}$ when $T$ is unknown.
- **Hazan (2016)** — *"Introduction to Online Convex Optimization"* [`SEARCH_WEB_SUMMARY`]. Standardizes anytime $O(1/\sqrt{t})$ vs. fixed-horizon $O(1/\sqrt{T})$ primal-dual learning rate schedules.
- **Verdict for `v4`:** `anytime_decay` ($\eta_t = c/\sqrt{t + t_0}$) in [horizon_pacing.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/src/controllers/horizon_pacing.py#L78-L81) has **0% primitive novelty**.

### Domain 3: Online Budget-Paced & Non-Stationary LLM Routing (2025–2026)
- **PILOT** (Panda et al., 2025 EMNLP Findings, `arXiv:2508.21141`) [`SOURCED_ARXIV_ABSTRACT`]: Prior-informed LinUCB + MCKP budgeting; requires online quality feedback.
- **BaRP** (Wei et al., 2025, `arXiv:2510.07429`) [`SOURCED_ARXIV_ABSTRACT`]: Contextual bandit routing from partial reward feedback.
- **ParetoBandit** (Taberner-Miller, 2026, `arXiv:2604.00136`) [`SOURCED_ARXIV_ABSTRACT`]: Online primal-dual pacer + geometric forgetting for pricing revisions; requires online quality feedback.
- **WISERouter** (Li, Gao & Lakshmanan, 2026, `arXiv:2607.23765`) [`SOURCED_ARXIV_ABSTRACT`]: Constrained contextual MAB + Adaptive LP.
- **SLARouter** (Woisetschläger et al., 2026, `arXiv:2606.19376`) [`SOURCED_ARXIV_ABSTRACT`] & **Anjarlekar, Etesami & Srikant (2026, `arXiv:2610.22695`)** [`SOURCED_ARXIV_ABSTRACT`]: Limited binary user-satisfaction / preference feedback routing.
- **DR-Sparse** (Lee & Wong, 2026, `arXiv:2609.00662`) [`SOURCED_ARXIV_ABSTRACT`]: Rolling sparse estimators under drifting mixtures with shadow-audit feedback.
- **ADP-HT** (Qin, Yu, Zhang & Zhang, 2026, `arXiv:2611.05835`) [`SOURCED_ARXIV_ABSTRACT`] & **GAR** (Sheshanarayana et al., 2026, `arXiv:2605.11603`) [`SOURCED_ARXIV_ABSTRACT`]: Pathwise remaining-budget pacing + $K$-bit tail-cost learning under task-success feedback.
- **Structural Contrast:** All above routers assume **online quality/reward/preference feedback** (or $K$-bit coarsened feedback).

### Domain 4: Offline LLM Routing, Cascades & Foundational Benchmarks
- **FrugalGPT** (Chen, Zaharia & Zou, 2023/TMLR, `arXiv:2305.05176`) [`SEARCH_WEB_SUMMARY` + `SOURCED_ARXIV_ABSTRACT`]: Sequential cascade + scoring function reducing API cost.
- **AutoMix** (Aggarwal, Madaan et al., 2023/NeurIPS 2024, `arXiv:2310.12963`) [`SEARCH_WEB_SUMMARY` + `SOURCED_ARXIV_ABSTRACT`]: Few-shot self-verification + POMDP escalation for black-box LLMs.
- **HybridLLM** (Ding et al., 2024 ICLR, `arXiv:2404.14618`) [`SEARCH_WEB_SUMMARY` + `SOURCED_ARXIV_ABSTRACT`]: Predicts quality gap between small and large models for test-time threshold tuning.
- **RouterBench** (Hu et al., 2024, `arXiv:2403.12031`) [`SEARCH_WEB_SUMMARY` + `SOURCED_ARXIV_ABSTRACT`]: 405K-outcome benchmark establishing multi-LLM cost-quality Pareto evaluation.
- **RouteLLM** (Ong et al., 2025 ICLR, `arXiv:2406.18665`) [`SEARCH_WEB_SUMMARY` + `SOURCED_ARXIV_ABSTRACT`]: Preference-trained binary router (similarity-weighted ranking, matrix factorization, BERT/causal classifiers).
- **CARROT / SPROUT** (Somerstep et al., 2025, `arXiv:2502.03261`) [`SOURCED_ARXIV_ABSTRACT`]: Minimax rate-optimal offline router predicting $(\hat{q}, \hat{c})$ and thresholding $q - \lambda c$.
- **Unified Routing & Cascading** (Dekoninck, Baader & Vechev, 2025 ICML, `arXiv:2410.10347`) [`SOURCED_ARXIV_ABSTRACT`].

### Domain 5: Label-Free Routing & Online Token-Budget Serving
- **Smoothie** (Guha, Chen, Chow, Khare & Ré, 2024 NeurIPS, `arXiv:2412.04692`) [`SEARCH_WEB_SUMMARY` + `SOURCED_ARXIV_ABSTRACT`]: Label-free routing via latent consensus over multi-LLM output embeddings (unbudgeted, requires multi-model completions).
- **Dual-Pool Token-Budget Routing** (Liu, He, Liu, Luo, Zhang & Chen, 2026, **`arXiv:2604.08075`**) [`SEARCH_WEB_SUMMARY`]: Canonical active paper (withdrawn duplicate `2604.09613` strictly banned). Uses online per-category EMA of bytes-per-token from `usage.prompt_tokens` receipts without labels—proving **online receipt-only EMA token/cost calibration is NOT novel** (0% primitive novelty for `EWMA-PM`).

### Domain 6: LLM Routing Quality Prediction & Pairwise / Bradley-Terry-Luce (BTL) Ranking
- **Bradley & Terry (1952, *Biometrika*)** [`SEARCH_WEB_SUMMARY`]: Foundational pairwise log-odds preference model $\log \frac{P(A \succ B)}{P(B \succ A)} = s_A - s_B$.
- **RouteLLM** (`arXiv:2406.18665`) [`SEARCH_WEB_SUMMARY`]: Already uses Bradley-Terry / matrix-factorization pairwise preference modeling for routing.
- **RouterDC** (NeurIPS 2024, `arXiv:2409.19886` / NeurIPS proceedings) [`SEARCH_WEB_SUMMARY`]: Dual contrastive routing across sample-LLM and sample-sample pairs.
- **EmbedLLM** (Zhuang et al., 2025 ICLR, `arXiv:2410.02223`) [`SEARCH_WEB_SUMMARY` + `SOURCED_ARXIV_ABSTRACT`]: Matrix-factorization embeddings predicting query-model compatibility.
- **Universal Model Routing** (Jitkrittum et al., 2026 ICLR, `arXiv:2502.08773`) [`SEARCH_WEB_SUMMARY` + `SOURCED_ARXIV_ABSTRACT`]: Zero-shot routing to unseen models via model representations.
- **EquiRouter** (Lai, Chen & Ye, 2026, `arXiv:2602.03478`) [`SOURCED_ARXIV_ABSTRACT`]: Diagnoses strong-model overpayment in offline quality prediction.
- **LLMRouterBench** (Li et al., 2026, `arXiv:2601.07206`) & **FusionFactory** (Feng et al., 2025/2026, `arXiv:2507.10540`) [`SOURCED_ARXIV_ABSTRACT`].
- **Verdict for `v4`:** Fitting pairwise difference Ridge / BTL log-odds or sklearn classifiers (`LogisticRegression`, `HistGBR`, `ExtraTrees`, `RandomForest`) strictly on `id_train` has **0% algorithmic novelty**; its value is purely empirical (measuring whether pairwise ordering accuracy improves matched-spend Pareto over MSE regression).

### Domain 7: Probability Calibration in ML & LLM Routing
- **Platt (1999)** — *"Probabilistic Outputs for Support Vector Machines"* [`SEARCH_WEB_SUMMARY`]: Parametric logistic sigmoid scaling $P(y=1|f) = (1+\exp(Af+B))^{-1}$.
- **Zadrozny & Elkan (2002, KDD)** — *"Transforming Classifier Scores into Accurate Multiclass Probability Estimates"* [`SEARCH_WEB_SUMMARY`]: Nonparametric monotonic PAV isotonic regression calibration.
- **Guo et al. (2017, ICML, `arXiv:1706.04599`)**, **Ovadia et al. (2019, NeurIPS, `arXiv:1906.02530`)**, **Minderer et al. (2021, NeurIPS, `arXiv:2106.07998`)** [`SOURCED_ARXIV_ABSTRACT` + `BIB_METADATA_DOI`]: Temperature/Platt scaling and calibration degradation under distribution shift (`Ovadia et al. 2019` directly predicts `id_val`-fit Platt/Isotonic calibration degrades on LODO OOD domains!).
- **Calibrated LLM Routing (2025–2026):**
  - **UCCI** (Kotte, 2026, `arXiv:2605.18796`) [`SEARCH_WEB_SUMMARY` + `SOURCED_ARXIV_ABSTRACT`]: Applies **isotonic regression** to LLM cascade uncertainty scores with $O(n^{-1/3})$ ECE bounds.
  - **RACER** (Hao, Zeng, Wei & Jing, 2026, `arXiv:2603.06616`) [`SEARCH_WEB_SUMMARY` + `SOURCED_ARXIV_ABSTRACT`]: Finite-sample conformal set routing bounding misrouting risk.
  - **CP-Router** (Su et al., 2025/AAAI, `arXiv:2505.19970`) [`SEARCH_WEB_SUMMARY` + `SOURCED_ARXIV_ABSTRACT`]: Conformal uncertainty routing between LLMs and LRMs.
  - **CopRoute** (Kasa, Kasa & Gupta, 2026, `arXiv:2610.13276`) & **MARC** (Hu et al., 2026, `arXiv:2611.20417`) [`SOURCED_ARXIV_ABSTRACT`].
- **Verdict for `v4`:** Applying Platt scaling, isotonic regression, or `id_val` per-model intercept correction to routing quality scores has **0% primitive novelty** (`Platt 1999`, `Zadrozny & Elkan 2002`, `UCCI 2026`). Moreover, `Ovadia et al. (2019)` warns that ID-calibrated post-hoc maps do **not** fix OOD domain shifts.

### Domain 8: Few-Shot Domain Probe Adaptation & James-Stein / Empirical-Bayes Shrinkage ($n/(n+k)$)
- **Robbins (1956)** & **James & Stein (1961)** / **Efron & Morris (1973, 1975)** [`SEARCH_WEB_SUMMARY`]: Classical Empirical-Bayes / James-Stein linear shrinkage $\hat{\theta}^{\text{EB}} = \mu_0 + \frac{n}{n+k}(\bar{y} - \mu_0)$ minimizing quadratic risk by shrinking small-sample target estimates toward a prior $\mu_0$ (here the frozen out-of-domain predictor $\hat{Q}$).
- **Important Disclosure Gate:** Any adaptation using $n$ labelled target-domain prompts is **Few-Shot Labelled Domain Adaptation**, **NOT** label-free! Calling it "label-free" or "zero-shot" is scientifically fraudulent.
- **Verdict for `v4`:** Residual correction $\hat{Q}_{\text{adapt}} = \hat{Q}_{\text{src}} + \frac{n}{n+k} \bar{\delta}_{\text{probe}}$ is **textbook Empirical-Bayes shrinkage** (`0%` primitive novelty). Its only defensible contribution is an **honest empirical & economic boundary test**: how many `(prompt, model)` labels $n \times M$ are required, whether it beats `[ORACLE: E_Q_Proxy]`, and whether amortized API + annotation costs break even over realistic horizons $T$.

### Domain 9: Active vs. Balanced Probing Economics & Bandit Exploration
- **Settles (2009/2010)** — *"Active Learning Literature Survey"* [`SEARCH_WEB_SUMMARY`]: Pool/stream-based uncertainty sampling (entropy/margin) vs. random/balanced sampling.
- **Li, Chu, Langford & Schapire (2010, WWW)** — *"A Contextual-Bandit Approach to Personalized News Article Recommendation"* (`LinUCB` & `Hybrid LinUCB`) [`SEARCH_WEB_SUMMARY`]: Upper-confidence exploration over disjoint and shared arm parameters.
- **Verdict for `v4`:** Comparing balanced all-model probing ($n \times M$ calls) vs. uncertainty/margin probing vs. top-$K$ / selected-arm probing is standard active-learning vs. bandit exploration economics—and `path_b` already proved naive unlabelled exploration (`StaleArmExplorer`) imposes a net budget tax (`-0.082` to `-0.133 pp`).

### Domain 10: Delayed/Censored Feedback Bandits & "Cold Death"
- **Joulani, György & Szepesvári (2013, ICML, `arXiv:1306.0686`)** [`SEARCH_WEB_SUMMARY`]: Additive stochastic vs. multiplicative adversarial delay penalties.
- **Vernade, Cappé & Perchet / Vernade et al. (`arXiv:1807.02089`)** [`SEARCH_WEB_SUMMARY`]: Bandits with stochastic delayed and censored feedback.
- **Link to `v3` & `v4`:** Explains `v3`'s `B3-SparseQ` / `AlertTriggered-SparseQ` collapse (`-0.919 pp` on `V3-EV5`, `p_holm_global = 8.49e-7`): greedy argmax selection induces non-ignorable censoring ("cold death") when noisy binary `{0,1}` residuals push an arm's estimate negative, justifying why balanced multi-arm probing is needed if target labels are collected.

### Domain 11: Adaptive Filtering, Bounded-Gram RLS, & Conditional `BiCaR` / `EWMA`
- **Fortescue, Kershenbaum & Ydstie (1981, *Automatica*)** [`BIB_METADATA_DOI`], **Salgado, Goodwin & Middleton (1988, *IJC*, `EFRA`)** [`SEARCH_WEB_SUMMARY`], **Horita et al. (2004, *IEEE TSP*, `Leaky RLS`)** [`BIB_METADATA_DOI`], **Russac, Vernade & Cappé (2019, NeurIPS, `arXiv:1909.09146`, `D-LinUCB`)** [`SEARCH_WEB_SUMMARY`], **Lai & Bernstein (2024, *IEEE TAC*, `arXiv:2308.04259`, `GFRLS`)** [`BIB_METADATA_DOI`].
- **Verdict:** Both `EWMA-PM` (`Liu et al., 2026`, `arXiv:2604.08075`) and `BiCaR-Shared` (`D-LinUCB` / `Leaky RLS`) have **0% primitive novelty**.

### Domain 12: Nonparametric SPC Sign-Run Control Charts (`SignRun-EWMA`)
- **Page (1954)** (`CUSUM`), **Hinkley (1971)** (`PHT`), **Bifet & Gavaldà (2007)** (`ADWIN`), **Graham, Chakraborti & Human (2011, *Quality Engineering*, 23(3), 227–241)** [`SEARCH_WEB_SUMMARY`], **Yang, Lin & Cheng (2011, *ESWA*)**.
- **Verdict:** `SignRun-EWMA` has **0% primitive novelty** and was shown in `v3` (`F1/F2/F3`, `p_holm_global = 0.638–1.0`) to be statistically indistinguishable from `EWMA-PM` once `pd_damped` stabilizes $\lambda_t$.

### Domain 13: Heavy-Tail Risk Control, Conformal Quantiles & Impossibility Bounds (`TrainP99`)
- **Gibbs & Candès (2021, NeurIPS, `arXiv:2106.00170`)** (`ACI`) [`SEARCH_WEB_SUMMARY`], **Angelopoulos, Candès & Tibshirani (2023, NeurIPS, `arXiv:2307.16895`)** (`Conformal PID`), **Qin et al. (2026, `arXiv:2611.05835`)** (`ADP-HT`).
- **Verdict:** `TrainP99` is elementary offline quantile robustification (`0%` novelty) and remains bounded by **Proposition 5** (post-call reasoning token tails break ex-ante caps on `Frontier_Tight` `1.687x` and `R2Bench_Tight` `1.390–1.639x` in `v3 EV4`).

### Domain 14: Decision-Focused Learning (`SPO+`) & Bottleneck/Regret Decomposition (`D1`)
- **Elmachtoub & Grigas (2022, *Management Science*, `DOI: 10.1287/mnsc.2020.3922`)** [`SEARCH_WEB_SUMMARY`] & **Mandi et al. (2024, *JAIR*)**: Regret decomposition and decision-focused alignment.
- **Lipsey & Lancaster (1956, *Review of Economic Studies*)** [`SEARCH_WEB_SUMMARY`]: Theory of the Second Best—explaining why partial oracle replacement (`TrueC-PD` with misspecified $\hat{Q}$) is non-monotone (`13/36` dev curves & `Frontier HLE`).
- **Critical `v4` Audit Finding on `D1` `E_Q_Proxy`:** Direct inspection of [exp_d1_oracle_headroom.py:140-241,495-496](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/experiments/exp_d1_oracle_headroom.py#L140-L241) confirms `fit_oof_eq_proxy` runs 3-fold random CV over `pool_idx = concatenate([tr, va, te, ood])`, leaking **2/3 of target-domain OOD queries, domain/subdataset one-hot priors, and `Q` accuracy distributions** into `EQ_oo`! Hence `D1`'s `+2.05 pp` (`+8.08 pp` FusionBench) is strictly an **`[ORACLE: Target-Domain Pooled]`** diagnostic ceiling, NOT a deployable predictor!

### Domain 15: LLM Overthinking, Reasoning Length & Truncation Confounding
- **Chen et al. (2024, `arXiv:2412.21187`)**, **Wu et al. (2025, `arXiv:2502.07266`)** [`SEARCH_WEB_SUMMARY`], **Su et al. (2025, `arXiv:2505.00127`)**, **Hassid et al. (2025, `arXiv:2505.17813`)** [`SEARCH_WEB_SUMMARY`], **Wei et al. (2025, `arXiv:2508.17627`)**.
- **Verdict:** Length-vs-correctness is established prior art; `v3 D2` proved raw negative correlations in routing benchmarks are `35–51%` cap artifacts (`WinoGrande` `DeepSeek-R1-Distill-Qwen-7B` `94%` artifact) plus shared prompt difficulty (`Spec 4` flips `SPROUT` and `AutoBench` signs).

### Domain 16: Silent LLM API Drift & Sequential Monitoring
- **Chen, Zaharia & Zou (2023, `arXiv:2307.09009`)** [`SEARCH_WEB_SUMMARY`], **Eyuboglu et al. (2024, FAccT)**, **Gao, Liang & Guestrin (2025, ICLR, `arXiv:2410.20247`)** [`SEARCH_WEB_SUMMARY`], **Abraham et al. (2026, `arXiv:2608.11803`)**.
- **Verdict:** Passive receipt monitoring (`C1`) misses quality degradation that preserves output length (`v3 D2` FN traps, `AUC 0.568–0.652`), and `AlertTriggered-SparseQ` collapsed (`-0.919 pp`, `p_holm_global = 8.49e-7` on `V3-EV5`).

### Domain 17: OOD Detection, Shift Triggers & Routing Benchmark Provenance
- **Lee et al. (2018, `arXiv:1807.03888`)**, **Sun et al. (2022, `arXiv:2204.06507`)**, **Mueller & Hein (2025, `arXiv:2505.18032`, Mahalanobis++)** [`SEARCH_WEB_SUMMARY`], **Yang et al. (2024, IJCV)**, **Traub et al. (2024, `arXiv:2407.01032`)**.
- **Benchmarks (`SEARCH_WEB_SUMMARY` + local audits):** `R2-Bench / R2-Router` (`JiaqiXue/R2-Bench-RouterArena`), `xRouteBench` (`ulab-ai/xRouteBench`), `LLMRouterBench` (`arXiv:2601.07206`), `FusionBench` (`arXiv:2507.10540`), `SPROUT` (`arXiv:2502.03261`), `RouterBench` (`arXiv:2403.12031`), `AutoBench-2026-10`. (Full token-cap and split-exposure audit in [dataset_provenance_audit_v4.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/dataset_provenance_audit_v4.md).)

---

## 3. Section 32 Ruthless Novelty Destruction Matrix (`omega_inf_v4`)

| Candidate `v4` Pillar | Closest Destroying Prior Art | Exact Conceptual Overlap (Stripping Renaming) | Primitive Novelty | Genuine Residual Scientific Value (If Any) | Hostile Reviewer Kill-Shot / Survival Gate |
|---|---|---|---|---|---|
| **1. Horizon Pacing** (`pd_damped eta=0.005`, `horizon_sqrt c/sqrt(T)`, `anytime_decay c/sqrt(t+t0)`) | `Agrawal & Devanur (2014/2016)`, `Balseiro et al. (2023)` (`10.1287/opre.2021.2242`), `Zinkevich (2003)`, `Hazan (2016)` | Standard $O(1/\sqrt{T})$ fixed-horizon and $O(1/\sqrt{t})$ anytime step-size schedules for primal-dual online allocation | **0%** | **Mechanistic & empirical stabilization insight:** diagnoses that legacy $\eta=0.02$ caused `3.3x–4.0x` excess $\lambda_t$ variance and tests whether $c/\sqrt{T}$ resolves the `T=600` (`WinoGrande` `-0.25 pp`) vs. `T=1000` (`R2-Bench`) speed-safety trade-off in a clean `3×3` factorial against cost calibration | **Kill-Shot:** *"Tuning a step size or plugging in textbook $c/\sqrt{T}$ is not a new algorithm."* **Survival Gate:** Must resolve `WinoGrande` `T=600` loss AND separate Controller main effect from Calibration main effect with zero dev-to-sealed leakage. |
| **2. Train-Only Quality Ranking & Calibration** (`Pairwise-Diff-Ridge`/BTL, `LogReg`/`HistGBC`/`ExtraTrees`, `Platt`/`Isotonic`/`id_val` intercept) | `RouteLLM (2025)` (BTL/MF), `HybridLLM (2024)`, `CARROT (2025)`, `Platt (1999)`, `Zadrozny & Elkan (2002)`, `UCCI (2026)`, `Ovadia et al. (2019)` | Off-the-shelf scikit-learn classifiers/regressors, pairwise BTL log-odds differences, and textbook Platt/Isotonic calibration fit on `id_val` | **0%** | **Causal diagnostic test:** quantifies how much of `D1`'s `+2.05 pp` (`+8.08 pp` FusionBench) headroom is actually recoverable *without* target-domain leakage, and tests whether pairwise model-ordering inversion rate—rather than MSE/ECE—drives matched-spend Pareto quality | **Kill-Shot:** *"`Ovadia et al. (2019)` already predicts ID-fit Platt/Isotonic fails under OOD shift, and TF-IDF/SVD Ridge/HGB cannot generalize zero-shot across unseen domains."* **Survival Gate:** Strict train-only firewall; honest reporting even if OOD gains are near zero. |
| **3. Few-Shot Labelled Domain Probes + $n/(n+k)$ Shrinkage & Probing Economics** | `James & Stein (1961)`, `Efron & Morris (1973/1975)`, `Settles (2009)`, `PILOT (2025)`, `SLARouter (2026)` | Empirical-Bayes / James-Stein linear shrinkage $w = n/(n+k)$ of target-domain probe residuals toward source prior, plus balanced vs. uncertainty sampling | **0%** | **Cleanest structural bridge & economic realism test:** quantifies the *exact* cost-benefit gap between zero-label routing ($n=0$) and small labelled probes ($n \in \{5..50\} \times M$ calls), exposing why balanced probing avoids bandit cold-death and computing exact net-of-cost break-even horizon $T^*$ | **Kill-Shot:** *"Probing $M=10..20$ LLMs on $n=20$ prompts costs $200..400$ labelled evaluations; once inference + annotation costs ($c_{\text{ann}}$) are deducted, net Pareto may lose for $T \le 1000$!"* **Survival Gate:** NEVER call label-free; strictly probe-eval disjoint; report both gross and net-of-cost break-even $T^*$. |
| **4. Conditional Cost Calibration** (`EWMA-PM`, `BiCaR-Shared`, `SignRun-EWMA`) | `Liu et al. (2026)` (`arXiv:2604.08075`), `Russac et al. (2019)` (`D-LinUCB`), `Horita et al. (2004)`, `Graham et al. (2011)` | Per-arm log-cost EMA, discounted bounded-Gram Ridge, and nonparametric sign-run EWMA SPC chart | **0%** | **Interaction & conditional-necessity test:** determines in the `3×3` factorial whether `EWMA-PM` / `BiCaR-Shared` remain indispensable under `A1` historical tariff shocks and linear-backbone shifts *after* $\eta$ pacing and $\hat{Q}$ are upgraded | **Kill-Shot:** *"`SignRun-EWMA` already failed significance vs. `EWMA-PM` under `pd_damped` (`p_holm_global = 0.64–1.0`), and `BiCaR-Shared` is mixed on LODO (`9/17`, `p=1.0`)."* **Survival Gate:** Do not promote `SignRun-EWMA` unless it beats `EWMA-PM` cleanly; scope `BiCaR-Shared` strictly to linear-backbone shared shifts. |
| **5. `TrainP99` Tail Guard** | `Gibbs & Candès (2021)` (`ACI`), `Qin et al. (2026)` (`ADP-HT`) | Offline 99th-percentile cost-ratio multiplier on `id_train` | **0%** | Practical baseline tail-risk dampener (`AutoBench Sealed25` `1.0004–1.0094x`) paired with empirical confirmation of **Proposition 5** | **Kill-Shot:** *"Cannot stop post-call reasoning spikes on `Frontier_Tight` (`1.69x–2.05x`) or `R2Bench_Tight` (`1.39x–1.64x`), and `pd_damped` worsens `F4` `max_br` (`+0.0136`, `p=0.045`)."* **Survival Gate:** Must always be paired with Proposition 5 impossibility disclaimer. |
| **6. `D1` Bottleneck Decomposition** (`PredC`, `EQ_Proxy`, `TrueQ_Outcome`, `OfflineLP`) | `Elmachtoub & Grigas (2022)`, `Mandi et al. (2024)`, `Lipsey & Lancaster (1956)` | Counterfactual ablation swapping in quality/cost/controller oracles one at a time | **0%** | **Diagnostic lens only (NOT an algorithm):** proves why cost calibration hits a ~`+0.76 pp` ceiling and why `TrueC-PD` is non-monotone (`13/36` curves) | **Kill-Shot:** *"`v3` `E_Q_Proxy` used 3-fold CV over pooled `tr+va+te+ood`, leaking target-domain accuracy into `+2.05 pp` (`+8.08 pp` FusionBench)!"* **Survival Gate:** Must explicitly re-tag `E_Q_Proxy` as `[ORACLE: Target-Domain Pooled]` and separate it from legitimate train-only $\hat{Q}$ and disjoint probe $\hat{Q}_{\text{probe}}$. |

---

## 4. Bottom-Line Novelty & Positioning Verdict for `omega_inf_v4`

1. **Zero Algorithmic Primitive Novelty Claimable:** Every mathematical building block across `v1`–`v4` (`EWMA-PM`, `D-LinUCB`/`BiCaR-Shared`, `SignRun-EWMA`, $c/\sqrt{T}$ / $c/\sqrt{t+t_0}$ pacing, Platt/Isotonic/BTL ranking, $n/(n+k)$ James-Stein shrinkage, `TrainP99`, counterfactual LP attribution) is **100% established classical or 2023–2026 prior art**.
2. **Where Defensible Scientific Contribution Sits:** Strictly in **causal attribution, boundary characterization, and economic realism**:
   - Retracting `v3`'s leaked `[ORACLE: E_Q_Proxy]` interpretation and quantifying the *true* deployable train-only vs. few-shot probe vs. oracle hierarchy;
   - Isolating **Controller pacing** vs. **Cost calibration** vs. **Quality ranking** main effects and interactions in a balanced factorial design;
   - Establishing the exact **financial break-even horizon $T^*$** and cold-death boundary for small labelled probe adaptation vs. zero-label routing.
