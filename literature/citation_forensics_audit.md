# Citation Forensics & Verification Audit Report

**Audit Date:** `2026-11-26`  
**Audited Source of Truth:** `literature/literature_registry.csv` (**65 total rows**), cross-checked against `literature/literature_funnel.json`, `literature/search_log.md`, `experiments/scripts/build_literature_forensics.py`, and `paper/references_verified_seed.bib`.  
**Constitution Rule:** **ZERO** fabricated papers, authors, DOIs, arXiv IDs, venues, or metrics. Every single entry in the 65-row registry is audited individually below, including **brutal exposure and quarantine of every automated ID collision and off-topic keyword false positive**.

---

## 1. Access Transparency & API Verification Disclosure

| Source / Access Channel | Status | Exact Audit Finding |
|---|---|---|
| **arXiv Export API** (`export.arxiv.org/api/query`) | `HTTP 200` (`SOURCED_ARXIV_ABSTRACT`) | Directly retrieved full XML metadata and verbatim abstracts for `37` initial anchor IDs + `3` secondary 2024–2026 routing papers = `40` abstracts retrieved (`4` initial IDs auto-dropped by relevance guards; **`36` arXiv entries retained in `literature_registry.csv`**). |
| **OpenAlex API** (`api.openalex.org/works`) | `HTTP 200` (`OpenAlex`) | Executed 9 systematic layer queries (`206` raw works returned across `L1`–`L8`) plus DOI enrichment for arXiv citation counts and conference venues. **`24` standalone OpenAlex rows** admitted (`REF039`–`REF062`). |
| **Crossref API** (`api.crossref.org/works/{doi}`) | `HTTP 200` (`Crossref DOI`) | Queried `9` exact DOIs; `7` resolved, `2` failed relevance guards, **`5` standalone Crossref rows** admitted (`REF034`–`REF038`). |
| **Open-Source Repositories** (`GitHub` / `HuggingFace`) | `HTTP 200` (`OBSERVED`) | Directly verified pricing tables and dataset commits (`somerstep/CARROT@970436b`, `CARROT-LLM-Routing/SPROUT-o3mini@d803149c`, `withmartian/routerbench@78402148`, `AutoBench/router-benchmark-2026-10@fd62968b`). |
| **Semantic Scholar API** (unauthenticated) | **`HTTP 429` (BLOCKED)** | Rate-limited upon probe (`state/capability_report.json` & `literature_funnel.json`). **Zero Semantic Scholar data is claimed or simulated.** |
| **Paywalled Publisher Full-Text PDFs** | **NOT READ (DISCLOSED)** | Paywalled full-text publisher PDFs were **NOT accessed and are NEVER claimed as full-text read**. All literature claims strictly bound to `SOURCED_ARXIV_ABSTRACT`, `OpenAlex` metadata, and `Crossref DOI` metadata. |

---

## 2. Reconciliation Between `literature_funnel.json`, `search_log.md`, and `literature_registry.csv`

Forensic cross-checking detected one benign timestamp-sync drift between `literature_funnel.json` and `search_log.md` (which we document transparently without editing unowned files):
- `experiments/scripts/build_literature_forensics.py` originally produced **62 rows** (`REF001`–`REF062`: `250` raw records, `241` unique screened, `37` arXiv abstracts retrieved), reflected in `literature/search_log.md`.
- Three critical 2024–2026 arXiv routing papers—`hao2026racer` (`arXiv:2603.06616`), `guha2024smoothie` (`arXiv:2412.04692`), and `kotte2026ucci` (`arXiv:2605.18796`)—were subsequently verified via arXiv and appended to `literature/literature_registry.csv`, `paper/references_verified_seed.bib`, and `literature/literature_funnel.json`, updating totals to **`253` raw / `244` unique / `40` arXiv abstracts / `65` included rows**.
- **Minor CSV Schema Finding:** Rows 64–66 (`hao2026racer`, `guha2024smoothie`, `kotte2026ucci`) have valid titles, authors, years, DOIs, URLs, arXiv IDs, and arXiv abstract snippets, but their `ref_id`, `peer_review_status`, `verification_source`, `retrieval_status`, and `inclusion_status` cells were left blank on append. They are verified `SOURCED_ARXIV_ABSTRACT` entries and tagged `VERIFIED_CITE_SCHEMA_NOTE` below.

---

## 3. Forensic Breakdown of All 65 Registry Rows

| Forensic Disposition Category | Row Count | Share of 65 | Downstream Citation Rule |
|---|---:|---:|---|
| **`VERIFIED_CITE` (On-Topic / Methodological, Complete Schema)** | **47** | 72.3% | Safe to cite freely with exact `bibkey` & verification tier (`30` arXiv+OpenAlex, `14` OpenAlex, `3` Crossref DOI) |
| **`VERIFIED_CITE_SCHEMA_NOTE` (Valid Appended arXiv Rows)** | **3** | 4.6% | Safe to cite (`hao2026racer`, `guha2024smoothie`, `kotte2026ucci`); `SOURCED_ARXIV_ABSTRACT` verified; CSV blank metadata cells noted |
| **`RECLASSIFIED_L4_CITE` (Valid Paper, Wrong Relevance Note)** | **1** | 1.5% | `REF030` (`Kristiadi2020200210118`, ICML 2020 ReLU overconfidence) — **cite ONLY for L4 calibration, NEVER as Balseiro et al. online allocation!** |
| **Subtotal: Forensically Usable Verified Corpus** | **51** | **78.5%** | **Exclusive citation pool for `literature_review_report.md`, `thesis_survey.md`, and final thesis** |
| **`QUARANTINED_ID_COLLISION` (Wrong Target Paper Retrieved)** | **3** | 4.6% | `REF029` (5G spectrum, not Balseiro), `REF034` (corporate governance, not Balseiro), `REF037` (time-series discriminant analysis, not Ledoit-Wolf) — **STRICTLY FORBIDDEN TO CITE** |
| **`EXCLUDED_OUT_OF_SCOPE` (Mismatched Note or Keyword False Positive)** | **11** | 16.9% | `REF031` (strategic reasoning survey, not cascades) + `10` OpenAlex `L7_Theses` false positives (`REF039`, `REF043`, `REF046`, `REF047`, `REF057`–`REF062`) — **DO NOT CITE AS LLM ROUTING PRIOR ART** |
| **Total Audited Rows in `literature_registry.csv`** | **65** | **100.0%** | **100% of rows individually accounted for** |

### 3.1 Critical Quarantine Deep-Dive (5 ID/Note Collisions Caught!)
Why did `REF029`, `REF030`, `REF031`, `REF034`, and `REF037` misfire in `build_literature_forensics.py`? Hard-coded candidate arXiv IDs and DOIs were queried live against arXiv/Crossref without title-match assertions on those five rows, so the live APIs returned the **true** papers at those identifiers, revealing that the hard-coded IDs belonged to completely different articles:
1. **`REF029` (`1902.07573`):** Intended for Balseiro et al. Dual Mirror Descent, actually Maziar Nekovee (2019), *Opportunities and Enabling Technologies for 5G Spectrum Sharing*. **QUARANTINED.**
2. **`REF030` (`2002.10118`):** Intended for Balseiro et al. online allocation, actually Kristiadi, Hein, & Hennig (ICML 2020), *Being Bayesian, Even Just a Bit, Fixes Overconfidence in ReLU Networks*. **RECLASSIFIED** to Layer 4 neural calibration; never cite for online allocation.
3. **`REF031` (`2404.01230`):** Intended for model cascades/abstention, actually Yadong Zhang et al. (2024), *LLM as a Mastermind: A Survey of Strategic Reasoning with Large Language Models*. **EXCLUDED (out-of-scope).**
4. **`REF034` (`10.1287/mnsc.2022.4357`):** Intended for Balseiro, Lu, & Mirrokni (2023) *Management Science*, actually Xue Jia & Rahul Menon (2023), *Shareholder Short-Termism, Corporate Control and Voluntary Disclosure*, *Management Science*. **QUARANTINED.**
5. **`REF037` (`10.1016/j.jmva.2003.08.002`):** Intended for Ledoit & Wolf (2004) *JMVA*, actually Kenji Sakiyama & Masanobu Taniguchi (2004), *Discriminant analysis for locally stationary processes*, *JMVA*. **QUARANTINED.**

**Absolute Truth Enforcement for Downstream Agents:**
- **NEVER** cite `REF029`, `REF034`, or `REF037` in any paper, thesis chapter, or presentation!
- **NEVER** invent DOIs or arXiv IDs for **Agrawal & Devanur** or **Balseiro et al.**! When positioning `BiCaR` against online primal-dual Bandits with Knapsacks, anchor formal citations to our **verified registry BwK papers** (`Badanidiyuru et al., 2013 [REF028]`; `Immorlica et al., 2022 [REF048]`; `Liu et al., 2022 [REF056]`; `Lucier et al., 2024 [REF049]`; `Avadhanula et al., 2021 [REF052]`), and if referencing the broader Agrawal & Devanur / Balseiro et al. dual-mirror-descent paradigm conceptually, explicitly state it is conceptual lineage pending verified registry addition.

---

## 4. Complete 65-Row Master Forensic Ledger (`literature/literature_registry.csv`)

| # | Ref ID | Bibkey | Year | Verification Tier | Verified Identifier (arXiv / DOI / OpenAlex) | Short Verified Title | Forensic Disposition |
|---:|---|---|---:|---|---|---|---|
| 1 | `REF001` | `Hu2024240312031` | 2024 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2403.12031` | RouterBench: A Benchmark for Multi-LLM Routing System | `VERIFIED_CITE` |
| 2 | `REF002` | `Ong2024240618665` | 2024 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2406.18665` | RouteLLM: Learning to Route LLMs with Preference Data | `VERIFIED_CITE` |
| 3 | `REF003` | `Ding2024240414618` | 2024 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2404.14618` | Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing | `VERIFIED_CITE` |
| 4 | `REF004` | `Dekoninck2024241010347` | 2024 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2410.10347` | A Unified Approach to Routing and Cascading for LLMs | `VERIFIED_CITE` |
| 5 | `REF005` | `Somerstep2025250203261` | 2025 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2502.03261` | CARROT: A Cost Aware Rate Optimal Router | `VERIFIED_CITE` |
| 6 | `REF006` | `Shirkavand2025250812491` | 2025 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2508.12491` | Cost-Aware Contrastive Routing for LLMs | `VERIFIED_CITE` |
| 7 | `REF007` | `Zhuang2024241002223` | 2024 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2410.02223` | EmbedLLM: Learning Compact Representations of Large Language Models | `VERIFIED_CITE` |
| 8 | `REF008` | `Aggarwal2023231012963` | 2023 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2310.12963` | AutoMix: Automatically Mixing Language Models | `VERIFIED_CITE` |
| 9 | `REF009` | `Chen2023230505176` | 2023 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2305.05176` | FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance | `VERIFIED_CITE` |
| 10 | `REF010` | `Chuang2024241013284` | 2024 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2410.13284` | Learning to Route LLMs with Confidence Tokens | `VERIFIED_CITE` |
| 11 | `REF011` | `Jitkrittum2025250208773` | 2025 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2502.08773` | Universal Model Routing for Efficient LLM Inference | `VERIFIED_CITE` |
| 12 | `REF012` | `Li2026260107206` | 2026 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2601.07206` | LLMRouterBench: A Massive Benchmark and Unified Framework for LLM Routing | `VERIFIED_CITE` |
| 13 | `REF013` | `Panda2025250821141` | 2025 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2508.21141` | Adaptive LLM Routing under Budget Constraints (PILOT) | `VERIFIED_CITE` |
| 14 | `REF014` | `TabernerMiller2026260400136` | 2026 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2604.00136` | ParetoBandit: Budget-Paced Adaptive Routing for Non-Stationary LLM Serving | `VERIFIED_CITE` |
| 15 | `REF015` | `Sheshanarayana2026260511603` | 2026 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2605.11603` | GAR: Carbon-Aware Routing for LLM Inference via Constrained Optimization | `VERIFIED_CITE` |
| 16 | `REF016` | `Anjarlekar2026261022695` | 2026 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2610.22695` | Chance-Constrained Personalized LLM Routing with Online Preference Learning | `VERIFIED_CITE` |
| 17 | `REF017` | `Qin2026261105835` | 2026 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2611.05835` | Pathwise-Budgeted LLM Routing: Online Allocation with K-Bit Tail-Cost Learning (ADP-HT) | `VERIFIED_CITE` |
| 18 | `REF018` | `Hu2026261120417` | 2026 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2611.20417` | When the Cheapest Feasible Router Fails: Auditing Deployment Commitments (MARC) | `VERIFIED_CITE` |
| 19 | `REF019` | `Zhang2025250211021` | 2025 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2502.11021` | Leveraging Uncertainty Estimation for Efficient LLM Routing | `VERIFIED_CITE` |
| 20 | `REF020` | `Su2025250519970` | 2025 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2505.19970` | CP-Router: An Uncertainty-Aware Router Between LLM and LRM | `VERIFIED_CITE` |
| 21 | `REF021` | `Kasa2026261013276` | 2026 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2610.13276` | CopRoute: Dependence-Aware Conformal Routing for Language Models | `VERIFIED_CITE` |
| 22 | `REF022` | `Traub2024240701032` | 2024 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2407.01032` | Overcoming Common Flaws in the Evaluation of Selective Classification Systems | `VERIFIED_CITE` |
| 23 | `REF023` | `Mueller2025250518032` | 2025 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2505.18032` | Mahalanobis++: Improving OOD Detection via Feature Normalization | `VERIFIED_CITE` |
| 24 | `REF024` | `Sun2022220406507` | 2022 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2204.06507` | Out-of-Distribution Detection with Deep Nearest Neighbors | `VERIFIED_CITE` |
| 25 | `REF025` | `Lee2018180703888` | 2018 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:1807.03888` | A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks | `VERIFIED_CITE` |
| 26 | `REF026` | `Guo2017170604599` | 2017 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:1706.04599` | On Calibration of Modern Neural Networks | `VERIFIED_CITE` |
| 27 | `REF027` | `Ovadia2019190602530` | 2019 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:1906.02530` | Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift | `VERIFIED_CITE` |
| 28 | `REF028` | `Badanidiyuru201313052545` | 2013 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:1305.2545` | Bandits with Knapsacks | `VERIFIED_CITE` |
| 29 | `REF029` | `Nekovee2019190207573` | 2019 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:1902.07573` | Opportunities and Enabling Technologies for 5G Spectrum Sharing | **`QUARANTINED_ID_COLLISION`** |
| 30 | `REF030` | `Kristiadi2020200210118` | 2020 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2002.10118` | Being Bayesian, Even Just a Bit, Fixes Overconfidence in ReLU Networks | **`RECLASSIFIED_L4_CITE`** |
| 31 | `REF031` | `Zhang2024240401230` | 2024 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2404.01230` | LLM as a Mastermind: A Survey of Strategic Reasoning with Large Language Models | **`EXCLUDED_OUT_OF_SCOPE`** |
| 32 | `REF032` | `Zhai2026260414853` | 2026 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2604.14853` | Adaptive Test-Time Compute Allocation for Reasoning LLMs via Constrained Policy Optimization | `VERIFIED_CITE` |
| 33 | `REF033` | `Mukherjee2026260932407` | 2026 | `SOURCED_ARXIV_ABSTRACT` + `OpenAlex` | `arXiv:2609.32407` | Opening LLM Judges: Recovering Preference Signals Beyond the Final Verdict | `VERIFIED_CITE` |
| 34 | `REF034` | `Jia2023CR34` | 2023 | `Crossref DOI` | `10.1287/mnsc.2022.4357` | Shareholder Short-Termism, Corporate Control and Voluntary Disclosure | **`QUARANTINED_ID_COLLISION`** |
| 35 | `REF035` | `Gu2026CR35` | 2026 | `Crossref DOI` | `10.1016/j.xinn.2025.101253` | A survey on LLM-as-a-judge | `VERIFIED_CITE` |
| 36 | `REF036` | `Yang2024CR36` | 2024 | `Crossref DOI` | `10.1007/s11263-024-02117-4` | Generalized Out-of-Distribution Detection: A Survey | `VERIFIED_CITE` |
| 37 | `REF037` | `Sakiyama2004CR37` | 2004 | `Crossref DOI` | `10.1016/j.jmva.2003.08.002` | Discriminant analysis for locally stationary processes | **`QUARANTINED_ID_COLLISION`** |
| 38 | `REF038` | `Wilcoxon1945CR38` | 1945 | `Crossref DOI` | `10.2307/3001968` | Individual Comparisons by Ranking Methods | `VERIFIED_CITE` |
| 39 | `REF039` | `Gamerman2006OA39` | 2006 | `OpenAlex` | `10.1201/9781003609636` | Markov Chain Monte Carlo: Stochastic Simulation for Bayesian Inference | **`EXCLUDED_OUT_OF_SCOPE`** (`L7`) |
| 40 | `REF040` | `Minderer2021OA40` | 2021 | `OpenAlex` | `10.48550/arxiv.2106.07998` | Revisiting the Calibration of Modern Neural Networks | `VERIFIED_CITE` |
| 41 | `REF041` | `Yue2025OA41` | 2025 | `OpenAlex` | `10.18653/v1/2025.acl-long.757` | MasRouter: Learning to Route LLMs for Multi-Agent Systems | `VERIFIED_CITE` |
| 42 | `REF042` | `Wang2021OA42` | 2021 | `OpenAlex` | `openalex.org/W3213979450` | Rethinking Calibration of Deep Neural Networks: Do Not Be Afraid of Overconfidence | `VERIFIED_CITE` |
| 43 | `REF043` | `Bottom2000OA43` | 2000 | `OpenAlex` | `openalex.org/W1581470671` | Consistent anticipatory route guidance (MIT Thesis) | **`EXCLUDED_OUT_OF_SCOPE`** (`L7`) |
| 44 | `REF044` | `Balanya2024OA44` | 2024 | `OpenAlex` | `10.1007/s00521-024-09505-4` | Adaptive temperature scaling for Robust calibration of deep neural networks | `VERIFIED_CITE` |
| 45 | `REF045` | `Zhang2025OA45` | 2025 | `OpenAlex` | `10.52202/085713-4719` | Router-R1: Teaching LLMs Multi-Round Routing and Aggregation via Reinforcement Learning | `VERIFIED_CITE` |
| 46 | `REF046` | `Nechi2023OA46` | 2023 | `OpenAlex` | `10.1145/3613963` | FPGA-based Deep Learning Inference Accelerators: Where Are We Standing? | **`EXCLUDED_OUT_OF_SCOPE`** (`L7`) |
| 47 | `REF047` | `Bundy1979OA47` | 1979 | `OpenAlex` | `openalex.org/W1673799265` | Solving mechanics problems using meta-level inference | **`EXCLUDED_OUT_OF_SCOPE`** (`L7`) |
| 48 | `REF048` | `Immorlica2022OA48` | 2022 | `OpenAlex` | `10.1145/3557045` | Adversarial Bandits with Knapsacks | `VERIFIED_CITE` |
| 49 | `REF049` | `Lucier2024OA49` | 2024 | `OpenAlex` | `10.48550/arxiv.2301.13306` | Autobidders with Budget and ROI Constraints: Efficiency, Regret, and Pacing Dynamics | `VERIFIED_CITE` |
| 50 | `REF050` | `Jaiswal2022OA50` | 2022 | `OpenAlex` | `10.48550/arxiv.2211.12850` | OOD-DiskANN: Efficient and Scalable Graph ANNS for Out-of-Distribution Queries | `VERIFIED_CITE` |
| 51 | `REF051` | `Zhang2023OA51` | 2023 | `OpenAlex` | `10.1109/tip.2023.3328478` | From Global to Local: Multi-Scale Out-of-Distribution Detection | `VERIFIED_CITE` |
| 52 | `REF052` | `Avadhanula2021OA52` | 2021 | `OpenAlex` | `10.1145/3442381.3450074` | Stochastic bandits for multi-platform budget optimization in online advertising | `VERIFIED_CITE` |
| 53 | `REF053` | `Mei2025OA53` | 2025 | `OpenAlex` | `10.1145/3787470.3787480` | OmniRouter: Budget and Performance Controllable Multi-LLM Routing | `VERIFIED_CITE` |
| 54 | `REF054` | `Feng2026OA54` | 2026 | `OpenAlex` | `10.18653/v1/2026.acl-long.775` | When One LLM Drools, Multi-LLM Collaboration Rules | `VERIFIED_CITE` |
| 55 | `REF055` | `Kumaran2026OA55` | 2026 | `OpenAlex` | `10.1038/s42256-026-01217-9` | Competing Biases underlie Overconfidence and Underconfidence in LLMs | `VERIFIED_CITE` |
| 56 | `REF056` | `Liu2022OA56` | 2022 | `OpenAlex` | `10.52202/068431-1202` | Non-Stationary Bandits with Knapsacks | `VERIFIED_CITE` |
| 57 | `REF057` | `Milolidakis2023OA57` | 2023 | `OpenAlex` | `10.1109/access.2023.3261128` | On the Effectiveness of BGP Hijackers That Evade Public Route Collectors | **`EXCLUDED_OUT_OF_SCOPE`** (`L7`) |
| 58 | `REF058` | `PolitzerAhles2018OA58` | 2018 | `OpenAlex` | `10.1525/collabra.100` | Eye Movement Evidence for Context-Sensitive Derivation of Scalar Inferences | **`EXCLUDED_OUT_OF_SCOPE`** (`L7`) |
| 59 | `REF059` | `MurraySmith2025OA59` | 2025 | `OpenAlex` | `10.1145/3762812` | Active Inference and Human–Computer Interaction | **`EXCLUDED_OUT_OF_SCOPE`** (`L7`) |
| 60 | `REF060` | `Quillien2021OA60` | 2021 | `OpenAlex` | `openalex.org/W3171170391` | A computational framework for social valuation inference (Thesis) | **`EXCLUDED_OUT_OF_SCOPE`** (`L7`) |
| 61 | `REF061` | `Sreedevi2007OA61` | 2007 | `OpenAlex` | `openalex.org/W1516008510` | Pollution routing in a tropical estuarine environment (Thesis) | **`EXCLUDED_OUT_OF_SCOPE`** (`L7`) |
| 62 | `REF062` | `Wu2013OA62` | 2013 | `OpenAlex` | `openalex.org/W2549172571` | Android Wi-Fi Location Awareness and Data Inference Heuristic (Thesis) | **`EXCLUDED_OUT_OF_SCOPE`** (`L7`) |
| 63 | *(blank)* | `hao2026racer` | 2026 | `SOURCED_ARXIV_ABSTRACT` | `arXiv:2603.06616` | RACER: Risk-Aware Calibrated Efficient Routing for Large Language Models | `VERIFIED_CITE_SCHEMA_NOTE` |
| 64 | *(blank)* | `guha2024smoothie` | 2024 | `SOURCED_ARXIV_ABSTRACT` | `arXiv:2412.04692` | Smoothie: Label Free Language Model Routing | `VERIFIED_CITE_SCHEMA_NOTE` |
| 65 | *(blank)* | `kotte2026ucci` | 2026 | `SOURCED_ARXIV_ABSTRACT` | `arXiv:2605.18796` | UCCI: Calibrated Uncertainty for Cost-Optimal LLM Cascade Routing | `VERIFIED_CITE_SCHEMA_NOTE` |

---

## 5. Verification Audit of Comparative Matrix Anchors

All 10 external comparator lines in the thesis comparative matrix map strictly to audited entries:
- `RouteLLM` → `REF002` (`VERIFIED_CITE`, `SOURCED_ARXIV_ABSTRACT` + `OpenAlex`)
- `RouterBench` → `REF001` (`VERIFIED_CITE`, `SOURCED_ARXIV_ABSTRACT` + `OpenAlex`)
- `CARROT` / `SPROUT` → `REF005` (`VERIFIED_CITE`, `SOURCED_ARXIV_ABSTRACT` + `OpenAlex`)
- `Smoothie` → `guha2024smoothie` (`VERIFIED_CITE_SCHEMA_NOTE`, `SOURCED_ARXIV_ABSTRACT`)
- `OmniRouter` → `REF053` (`VERIFIED_CITE`, `OpenAlex`)
- `ParetoBandit` → `REF014` (`VERIFIED_CITE`, `SOURCED_ARXIV_ABSTRACT` + `OpenAlex`)
- `ADP-HT` → `REF017` (`VERIFIED_CITE`, `SOURCED_ARXIV_ABSTRACT` + `OpenAlex`)
- `RACER (2026)` → `hao2026racer` (`VERIFIED_CITE_SCHEMA_NOTE`, `SOURCED_ARXIV_ABSTRACT`)
- `UCCI (2026)` → `kotte2026ucci` (`VERIFIED_CITE_SCHEMA_NOTE`, `SOURCED_ARXIV_ABSTRACT`)
- `Online Primal-Dual BwK` → `REF028` (`SOURCED_ARXIV_ABSTRACT` + `OpenAlex`), `REF048`, `REF049`, `REF056` (`OpenAlex`); conceptual dual-mirror-descent lineage (`Agrawal & Devanur`, `Balseiro et al.`) explicitly flagged as unindexed external context (zero fabricated DOIs; collided rows `REF029`, `REF030`, `REF034` quarantined).

**Audit Verdict:** **PASSED WITH QUARANTINE ENFORCEMENT.** Zero fabricated citations exist in the 51-paper verified core; all 14 defective/off-topic rows are explicitly isolated and documented so no downstream thesis section can inadvertently propagate a metadata collision.
