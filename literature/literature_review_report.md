# Systematic Literature Review Report (2024–2026 LLM Routing & Classical Adaptive Control Synthesis)

**Canonical Reframed Title:** *Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength*  
**Registry Baseline:** `literature/literature_registry.csv` (**83 data rows**: 65 baseline API rows [14 quarantined ID-collision/off-topic rows] + 18 verified 2025–2026 LLM routing & classical adaptive RLS entries, `REF067–REF084`)  
**Verified Bibliography:** `paper/references.bib` (**58 verified cited entries**, mirrored in `paper/references_clean_pool.bib`)  
**Evidence & Access Integrity Policy:**
- Every work discussed below is anchored strictly to `literature/literature_registry.csv` and `paper/references.bib` using verified arXiv XML abstracts/metadata, OpenAlex records, Crossref DOIs, or direct publisher bibliographic metadata.
- **Access Disclosures:** Unauthenticated Semantic Scholar API returned `HTTP 429` (logged in `state/capability_report.json`); paywalled publisher full-text PDFs are NOT claimed as full-text read unless publicly hosted/verified; quarantined collision rows (`REF029`, `REF034`, `REF037`, `REF031`, `REF039`, `REF043`, `REF046`, `REF047`, `REF057`–`REF062`) are never cited as LLM-routing evidence.

---

## 1. PRISMA Screening Summary & 2026 Frontier Positioning

From `253` raw baseline candidates plus targeted 2025–2026 LLM-routing and classical adaptive filtering expansions (`83` total registry rows, `69` active non-quarantined verified records), the literature divides sharply into four pillars.

### 1.1 Offline & Risk-Calibrated Multi-LLM Routers
Foundational benchmarks (`RouterBench`, `Hu2024240312031`; `LLMRouterBench`, `Li2026260107206`; `FusionFactory`/`FusionBench`, `Feng2025250710540`) and offline routers (`FrugalGPT`, `Chen2023230505176`; `Hybrid LLM`, `Ding2024240414618`; `RouteLLM`, `Ong2024240618665`; `AutoMix`, `Aggarwal2023231012963`; `Unified Routing & Cascading`, `Dekoninck2024241010347`; `CARROT`, `Somerstep2025250203261`; `EmbedLLM`; `Universal Model Routing`, `Jitkrittum2025250208773`; `OmniRouter`, `Mei2025OA53`; `EquiRouter`, `Lai2026EquiRouter`) sweep static offline cost-quality tradeoffs $\lambda$. Similarly, uncertainty- and risk-calibrated routers (`Self-REF`, `Chuang2024241013284`; `CP-Router`, `Su2025250519970`; `RACER`, `hao2026racer`; `UCCI`, `kotte2026ucci`; `CopRoute`, `Kasa2026261013276`; `MARC`, `Hu2026261120417`) assume supervised calibration sets rather than closed-loop online cumulative dollar pacing under unforeseen billing drift.

### 1.2 Online Budget-Paced & Bandits-with-Knapsacks Routing (2025–2026 Frontier)
Online resource-allocation pacing builds on Stochastic/Adversarial/Non-Stationary BwK (`Badanidiyuru 2013`; `Agrawal & Devanur 2016`; `Immorlica 2022`; `Liu 2022`; `Balseiro et al. 2023` [`10.1287/opre.2021.2242`]; `Lucier et al. 2024`). Between 2025 and Nov 2026, direct online budgeted LLM routing expanded rapidly:
- **PILOT** (`Panda2025250821141`, EMNLP 2025 Findings): Prior-informed LinUCB contextual bandit + multi-choice knapsack budgeting; requires **online quality feedback $y_t$**.
- **BaRP** (`Wei2025BaRP`, `arXiv:2510.07429`): Preference-tunable contextual bandit learning from partial **bandit reward feedback $y_t$**.
- **ParetoBandit** (`TabernerMiller2026260400136`, `arXiv:2604.00136`): Online EMA primal-dual pacer + geometric forgetting to track provider pricing revisions; requires **online quality feedback $y_t$**.
- **WISERouter** (`Li2026WISERouter`, `arXiv:2607.23765`): Constrained contextual MAB + Adaptive LP under $\epsilon$-first exploration; requires **online reward labels $y_t$**.
- **SLARouter** (`Woisetschlaeger2026SLARouter`, `arXiv:2606.19376`) & **Anjarlekar et al.** (`Anjarlekar2026261022695`): Sparse/chance-constrained reliability routing from binary user feedback $y_t$.
- **DR-Sparse** (`Lee2026DRSparse`, `arXiv:2609.00662`): Rolling sparse estimators under drifting mixtures & shared budgets using shadow-audit feedback.
- **ADP-HT** (`Qin2026261105835`, `arXiv:2611.05835`): Pathwise remaining-budget pacing + $K$-bit tail-cost learning under task-success feedback $y_t$ (and `GAR`, `Sheshanarayana2026260511603`, carbon-aware primal-dual routing).

### 1.3 Existing Label-Free & Online Receipt-Calibration Precedents (No Overclaiming!)
Crucially, **this thesis does NOT claim to be the first label-free budgeted router or the first online EMA token/cost calibrator**:
1. **Smoothie** (`guha2024smoothie`, `arXiv:2412.04692`) pioneered label-free LLM selection via multi-model latent consensus (unbudgeted).
2. **Dual-Pool Token-Budget Routing** (`Liu2026DualPool`, `arXiv:2604.08075`; Liu, He, Liu, Luo, Zhang & Chen, 2026) learns a per-category bytes-to-token ratio online via an exponential moving average of `usage.prompt_tokens` feedback, to dispatch requests between short- and long-context GPU pools of a homogeneous vLLM fleet. (It supersedes an earlier listing that arXiv withdrew on 2026-04-14 as a duplicate.)
3. **PriLLM** (`Guo2025PriLLM`, `arXiv:2511.09062`) models provider-side dynamic Stackelberg pricing games (orthogonal to client-side fixed-budget pacing).

**Exact Unoccupied Scientific Gap:** When *both* quality labels $y_t$ AND multi-model consensus completions are absent (single-call gateway receiving only post-call invoice $c_t$ while routing via frozen ex-ante predictors $\hat{q}, \hat{c}$), no prior work (a) proved **heterogeneous cost-shift KKT impossibility** for scalar pacers (`Theorem 1`) + symmetric ID starvation (`Proposition 2`), or (b) systematically mapped the **empirical regime boundaries** separating per-model `EWMA-PM` (tariff drift), shared discounted ridge `BiCaR-Shared` (linear-backbone shared query shifts), hierarchical `BiCaR-Hier-Clip` (mixed-regime trade-offs and Gauss-Seidel intercept leakage), nonlinear `HistGBR` capacity (absorbing static domain curvature), passive price-cut blindness, and heavy-tail reasoning overruns (`Proposition 5`).

### 1.4 Classical Control & Adaptive Filtering Lineage of Regularized Forgetting RLS
All online cost estimators in our study directly reuse classical estimation machinery and explicitly credit it:
- **Covariance Wind-Up & Persistency of Excitation (PE):** `Johnstone et al. (1982)`, `Goodwin & Sin (1984)`, `Ljung (1999)`.
- **Variable & Directional Forgetting:** `Fortescue et al. (1981)`, `Kulhavý & Kárný (1984)`, `Bittanti et al. (1990)`.
- **Bounded-Gram / Leaky / Resetting Forgetting RLS:** Exponential forgetting with an undecayed Tikhonov anchor is algebraically equivalent to EFRA (`Salgado, Goodwin, & Middleton, 1988`, `DOI:10.1080/00207178808906026`), Leaky RLS (`Horita et al., 2004`, `DOI:10.1109/TSP.2004.834212`), `Ioannou & Sun (1996)`, D-LinUCB (`Russac, Vernade, & Cappé, 2019`, `arXiv:1909.09146`), and Generalized Forgetting RLS (`Lai & Bernstein, 2024`, `DOI:10.1109/TAC.2024.3394351`). `BiCaR-Hier` additionally adapts the shared + per-arm decomposition of `Hybrid LinUCB` (`Li et al., 2010`) and Gauss-Seidel backfitting (`Buja et al., 1989`).
- **Finite-Precision Covariance Stabilization:** `Bierman (1977)` (UD factorization) and `Sayed (2008)` (QR-RLS and Joseph-form symmetrized updates), directly compared against Sherman-Morrison RLS breakdown in our `T=5,000–6,000` real-data experiments (`Proposition 4`).
