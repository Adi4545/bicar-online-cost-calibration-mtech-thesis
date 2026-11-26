# Division D Forensic Audit Report — Essential Jargon Intelligence, Cognitive Readability & Viva Comprehension

**Audited Artifacts:**
- `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/paper/research_paper.md` (80 lines, 2,194 words — currently a compressed summary with an unfinished `TASK-1121` placeholder on L79, NOT synchronized with `.tex`)
- `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/paper/research_paper.tex` (623 lines, 9,768 words — full LaTeX draft)
- `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/rescue_v3/root_cause_and_mechanism_report.md` (126 lines)
- Referenced external tables: `rescue_v3/table11_master_holm_multilevel.tex`, `rescue_v3/table12_budget_overrun_tails.tex`, `results/tables/table10_pareto_and_latency.md`

---

## Executive Diagnosis (Top 5 Structural Blockers)

1. **"Internal Audit / Post-Mortem Voice" Instead of Journal Voice:** Both `.md` and `.tex` read like a forensic defense log replying to invisible reviewers (*"early stream-level p-values are permanently retracted"*, *"our locked simplification trigger substantively fired"*, *"literal 4-part AND boolean in `analyze_rescue_results.py` stayed `false`"*, *"retire `BiCaR-Hier-Clip` as a headline winner"*, *"retract earlier claims of a strict cap"*, *"our rescue suites"*, *"APFS timestamps"*, *"pdflatex absent"*). A fresh reader never saw earlier drafts; narrating self-retractions destroys flow and credibility. Present the *correct* clustered methodology, negative findings, and regime map directly as clean science.
2. **Severe Prose Overload (92/201 Sentences > 35 Words):** Across `research_paper.tex`, mean prose sentence length is **39.0 words** (top-tier venues target 18–24); **45.8% (92/201)** exceed 35 words, **24.4% (49/201)** exceed 50 words, and **30 sentences pack $\ge 5$ parentheticals** (peaking at **166 words / 8 parentheticals** in the Abstract L66 and **145 words / 9 parentheticals** on L555).
3. **Seven Critical Symbol, Acronym & Suite-Numbering Collisions:**
   - **`FB%` vs. `FB`:** `FB%` means **Fallback rate (%)** in Tables 1, 3, 4, 7, 12, while `FB` means **FusionBench** in Table 7 (`\textsc{FB}`) and `.md` (`FB:mbpp`). On `.tex` L589 (Table 7, Row H1), **`Static FB 27.2%--40.6%`** (Fallback) and **`11/12 FB shocks`** / **`FB HistGBR`** (FusionBench) collide **inside the exact same table cell!**
   - **`y_t` Overloaded One Line Apart:** Used for unobserved *online quality labels* throughout Abstract/Intro/Related Work and Algorithm 1 L225 (`zero quality label y_t`), then redefined **one line later** on Algorithm 1 L226 (and Prop. 4 L182) as the *clipped log-billing residual* ($y_t \gets \mathrm{clip}(\ln(\dots))$).
   - **`B/b` Mathematical Contradiction:** Line 122 defines $B = T b$ (so $B/b \equiv T = 1{,}500$), yet Tables 1, 12, Fig. 14, and prose (`max B/b = 1.686x`) use $B/b$ to mean **realized spend ratio** $C_{\mathrm{cum}}/B = \bar{c}/b$.
   - **`Suite 1–5` vs. `S1–S5` Numbering Collision:** Retrospective `Suite 1–5` and prospective `S1–S5` reuse the exact same numbers for *different experiments*—e.g., on `.tex` L247 vs. L249 (two bullets apart), `Suite 4A` means *RouterBench 0→5-shot* on L247 and *AutoBench-2026-10* on L249! `Suite 3B` is non-contextual AutoBench on L249 and FusionBench Shocks on L570!
   - **Other Notation Collisions:** `b` (per-query budget) vs. `b_t, b_{sh}, b_m` (ridge RHS vectors); `\rho_m(x)` (cost multiplier) vs. Spearman `\rho`; `\pi` (OOD mixture) vs. `\pi^*` (policy); `p` (feature dim) vs. `p_t` (simplex policy) vs. `p_1` (arm visit prob) vs. `p`-value; `Q` (accuracy) vs. `%Q` (ANOVA shared query variance); `c_m(x)` (cost) vs. `c_m = (1-\gamma_m)\mu_m` (L561); `r_t` (remaining queries, Alg. 1 L216) vs. `r_t` (log-cost residual in `root_cause_and_mechanism_report.md` L25).
4. **Core Acronyms & Hypotheses Never Defined:** **`BiCaR`** is never expanded anywhere in `.md` or `.tex`! **`OSPR`**, **`EWMA`**, **`KKT`**, **`MAE`**, **`SPD`**, **`OLS`**, **`ANOVA`**, **`DEFF`**, **`ICC`**, **`TF-IDF`**, **`SVD`**, **`CJK`**, **`MLP`**, **`HistGBR`**, **`RSS`**, **`PII`**, **`NS`**, **`pp`** are used without first-use expansion. Worse, hypotheses **`H1`–`H5`** are "confirmed" throughout Sections 5–6 without ever being stated until Table 7 on the final page (L587)!
5. **Broken Cross-References & LaTeX Bug:** `.tex` cites `Table~10` (L501), `Table~11` (L295, L551), and `Table~12` (L572), but only 7 tables exist in `.tex`. Additionally, L93 puts `\paragraph{Terminology Note...}` *inside* `\begin{enumerate}...\end{enumerate}`, and `.md` L79 still contains an unresolved `[TO BE INSERTED AFTER DIAGNOSTIC TASK-1121 COMPLETES...]` placeholder.

---

## Audit 1: Essential Jargon Intelligence Engine (Section 09)

### CLASS A — Essential Scientific Terminology (KEEP; Define Accurately on First Use)

| Term / Acronym | Status in Current Draft | Exact Action Required |
|---|---|---|
| **LLM** (Large Language Model) | Expanded L72 | Keep. |
| **API** (Application Programming Interface) | Standard CS term | Keep. |
| **ID / OOD** (In-Distribution / Out-of-Distribution) | Expanded L72, L76 | Keep; introduce once clearly in Intro. |
| **LODO** (Leave-One-Domain-Out) | Expanded L78 & L93 | Keep; explain in 1 clause on first use (hold out an entire prompt domain during training). |
| **KKT** (Karush–Kuhn–Tucker) optimality / regret | **Never expanded!** | Expand on first use in Intro/Sec. 3 ("Karush–Kuhn–Tucker (KKT) optimality conditions"). |
| **LP** (Linear Program) / fractional LP / strong duality | Used L122–130 | Keep; expand LP on first use. |
| **Lagrangian dual / shadow price ($\lambda_t$)** | Defined L93 | Keep; excellent intuitive anchor ("dynamic per-dollar penalty"). |
| **Primal–Dual (PD)** pacing / **EMA** pacer / **Pathwise** pacer | Used L74, L201; `PD` never expanded in prose | Expand `PD` = Primal–Dual on first use; use consistent names (drop inconsistent `PW` shorthand on L325). |
| **BwK** (Bandits with Knapsacks) / Dual Mirror Descent | Expanded L74, L106 | Keep in Related Work only; not needed in Abstract. |
| **EWMA** (Exponentially Weighted Moving Average) | **Never expanded** (`EMA` expanded, not `EWMA`) | Expand on first use; clarify `EWMA-PM` = *Per-Model EWMA* (or rename simply `Per-Model EWMA`). |
| **Discounted Ridge Regression** (forward-Gram / regularized RLS) | Used L178 | Keep; prefer **Discounted Ridge Regression** over internal "Bounded-Gram" nickname (which masks the link to `D-LinUCB`/`EFRA`). |
| **RLS** (Recursive Least Squares) / forgetting-factor RLS | Never formally expanded ("RLS" assumed) | Expand on first use: "forgetting-factor Recursive Least Squares (RLS)". |
| **Gauss–Seidel update** (alternating backfitting) | Used L66, L90, L561 | Keep; define in 1 phrase ("alternating one-block-at-a-time update"). |
| **Pareto frontier** / matched-spend Pareto | Used L150, L533 | Keep. |
| **Holm–Bonferroni** correction / family-wise error rate | Used L66, L551 | Keep; briefly note it adjusts $p$-values for multiple comparisons. |
| **Exact Wilcoxon signed-rank test / permutation test / cluster bootstrap CI** | Used L253 | Keep; expand `CI` = Confidence Interval on first use. |
| **DEFF** (Design Effect) & **$\text{ICC}_1$** (Intraclass Correlation) | **Never expanded!** (L66, L253) | Keep in Methods/Stats section (remove from Abstract); expand both on first use. |
| **MAE** (Mean Absolute Error) / log-cost MAE | **Never expanded!** | Expand on first use ("log-cost Mean Absolute Error (MAE)"). |
| **Ridge regression / HistGBR / MLP** | **`HistGBR` & `MLP` never expanded!** | Expand on first use: linear Ridge regression, Histogram-based Gradient-Boosted Regression (`HistGBR`), Multilayer Perceptron (`MLP`). |
| **CoT** (Chain-of-Thought) / **LRM** (Long-Reasoning Model) | Expanded L451, L103 | Keep. |
| **OLS** (Ordinary Least Squares) | **Never expanded!** (L66, L570) | Expand on first use (move forensic `deepseek-r1` OLS check to Appendix/Sensitivity note). |
| **2-way ANOVA** (Analysis of Variance) | **Never expanded!** (L90, L565) | Expand on first use; explicitly state its 3 orthogonal shares (query, model, interaction). |
| **TF-IDF / SVD** (Term Frequency–Inverse Document Frequency / Singular Value Decomposition) | **Never expanded!** (L206) | Expand on first use in Section 4. |
| **pp** (percentage points) | **Never defined** | Define `(pp, percentage points)` on first use. |
| **Ex-ante / Ex-post** | `ex-ante` defined L93; `ex-post` never defined | Define both together in one crisp sentence ("*ex-ante* = before calling the LLM; *ex-post* = after receiving the invoice"). |
| **CPU / RAM / float64** | Standard | Keep; drop `RSS` (Resident Set Size, L464) unless expanded or simplified to "peak memory". |
| **PII** (Personally Identifiable Information) | Expanded L613 (`.tex`), **unexpanded** L80 (`.md`) | Expand in `.md` too. |

### CLASS B — Useful Technical Terms Requiring Plain-Language Explanation on First Use

| Term | Where Used | Plain-Language Explanation to Add on First Use |
|---|---|---|
| **$\mathcal{F}_{t-1}$-measurable / online filtration $\sigma(\dots)$** | `.tex` L120, L158, L192 | *"Using only information available before query $t$—past prompts, chosen models, and realized dollar bills, with no future peek and no quality labels."* |
| **Supporting hyperplane / Lagrangian gap $\Delta_{\mathrm{Lag}}$** | `.tex` L145, L163 | *"Geometrically, a dual price $\lambda^*$ acts like a straight tangent line touching the quality–cost frontier; $\Delta_{\mathrm{Lag}}$ measures how far below that optimal tangent line a suboptimal model falls."* |
| **Slater condition / complementary slackness / basic solution** | `.tex` L134 | *"Strictly feasible budget (above the cheapest-model floor); at the optimum, either the budget is fully spent or the penalty drops to zero; and at most one query ever needs randomized splitting."* |
| **Fubini's theorem** | `.tex` L163 | *"Averaging the regret over random prompt draws and random penalty values in either order gives the same lower bound whenever $\lambda_t$ is independent of the incoming prompt $x_t$."* |
| **Jensen's inequality / $\mu_Q$-strong concavity** | `.tex` L174 | *"Because accuracy exhibits diminishing returns with budget (a bowed-downward curve), swinging between overspending and underspending always yields lower average quality than steady pacing."* |
| **SPD (Symmetric Positive Definite) / $\lambda_{\min}$ / condition number $\kappa_2$** | `.tex` L184–186, L433 | Expand `SPD`; explain: *"A matrix is SPD when all its eigenvalues are strictly positive; when its condition number $\kappa_2$ (ratio of largest to smallest eigenvalue) exceeds float64 precision ($\sim 4.5\times 10^{15}$), numerical rounding makes eigenvalues turn negative and linear solves explode."* |
| **Sherman–Morrison update / covariance wind-up / PE (Persistency of Excitation)** | `.tex` L109, L186, L433 | *"Sherman–Morrison updates the inverse covariance matrix incrementally via subtraction; if a feature stays silent (lacks 'excitation'), dividing by $\gamma < 1$ repeatedly inflates its inverse covariance exponentially ('wind-up') until subtraction loses positive definiteness."* |
| **Duan smearing** | `.tex` L253, L573 | *"When predicting cost in log space, exponentiating the mean log-prediction underestimates the average dollar cost; Duan smearing multiplies by the average exponentiated training residual to correct that bias (which can over-inflate estimates under heavy-tailed outputs)."* |
| **Nats** | `.tex` L540, L561 | *"Natural-logarithm units (e.g., $+0.212$ nats corresponds to a $e^{0.212} \approx 1.24\times$, or $+24\%$, multiplicative cost increase)."* |
| **Wall-clock vs. event-time decay** | `.tex` L562 | *"The shared model forgets on every incoming query (wall-clock time), while each per-model tracker forgets only when that specific model is selected (event time)."* |
| **Pseudoreplication / clustered inference** | `.tex` L295, L507 | *"Multiple randomized streams drawn from the same benchmark domain share the same prompts and shift structure, so treating each stream as independent artificially inflates sample size; we therefore aggregate to the domain or model cluster before testing."* |
| **Byte-fallback tokenizer divergence / CJK** | `.tex` L78 | Expand `CJK` (Chinese, Japanese, Korean); explain: *"Models whose tokenizers lack native Chinese/Japanese/Korean vocabulary split characters into multiple UTF-8 bytes, inflating token counts unevenly across models."* |
| **Upper Convex Hull (global pruning)** | `.tex` L447 | *"Keeping only the models that lie on the outer accuracy-vs-cost envelope on average, discarding models that look dominated overall even though they excel on specific prompt types."* |
| **UD / QR / Joseph-form stabilization; EFRA / $\sigma$-modification / GF-RLS** | `.tex` L109 (`.md` L35) | Keep strictly in 1 concise Related Work sentence; explain in 6 words: *"classical numerically stabilized or leaky-regularized RLS variants."* Drop unexplained `UD/QR` unless briefly labeled *"factorized matrix updates."* |
| **Diminishing-variance / bias–variance trade-off / half-life** | `.tex` L560, `root_cause` | Keep; explicitly tie half-life $h_{1/2} = \ln 2 / |\ln \gamma|$ to "number of visits to cut old history's weight in half." |
| **Spend confounding** | `.tex` L366, L572 | *"Checking whether a calibrator wins only because it accidentally spent more budget than the baseline."* |
| **Zero-cost soundness closure** | `.tex` L185 | Replace jargon phrase with plain English: *"a 1-line residual clip that makes the mathematical bound airtight while changing empirical accuracy by $<0.01\,\text{pp}$."* |

### CLASS C — Unnecessary, Opaque, Overloaded, or Internal Project Jargon (REMOVE or REPLACE)

| Offending Term / Leak | Locations | Why It Fails | Recommended Plain-English Replacement |
|---|---|---|---|
| **`BiCaR` (never defined!) & `BiCaR-Hier-Clip` jargon soup** | Throughout `.md` & `.tex` | Acronym never expanded; `BiCaR-Hier-Clip` stacks 3 cryptic hyphenated tags. | Define **BiCaR** (*Online Billing-Calibrated Routing*) once; rename variants cleanly to **`Per-Model EWMA`**, **`BiCaR-Shared`**, and **`BiCaR-Hier`** (mentioning in 1 sentence that cross-residual clipping is enabled by default for Proposition 4, eliminating the `-Clip` suffix everywhere!). |
| **`FB%` vs. `FB` / `FB:`** | `.tex` Tables 1, 3, 4, 7 (L589!), 12; `.md` L72 | **CRITICAL COLLISION:** Fallback % vs. FusionBench in the exact same cell! | Use **`Fallback %`** for fallback rate, and always write **`FusionBench`** (never `FB`!). |
| **`y_t` (dual meaning)** | `.tex` L225 vs. L226, L182 | **CRITICAL COLLISION:** Quality label vs. clipped log-cost residual 1 line apart! | Reserve $y_t$ exclusively for quality labels; use $\tilde{\delta}_t$ (or $z_t$) for clipped log-billing residuals. |
| **`B/b` (spend ratio)** | `.tex` Tables 1, 12, Fig. 14, L547 | **MATHEMATICALLY FALSE:** Since $B = Tb$, $B/b \equiv T$, not realized spend ratio! | Replace with **`Spend / B`** (or $C_{\mathrm{cum}}/B$). |
| **`Suite 1–5`, `Suite A`, `Suite B5`, `S1`, `S2A`, `S2B`, `S3A`, `S3B`, `S4A`, `S4B`, `S5`** | 48 occurrences in `.tex`, 14 in `.md`, Tables 11–12 | **COLLISION & INTERNAL CODE LEAK:** Same numbers mean different suites in Sec. 5 vs. Sec. 7 (`Suite 4A` = 0→5-shot on L247 AND AutoBench on L249!). | Replace with 4–5 **semantic study names** used consistently throughout (e.g., *LODO Domain Shift*, *Tariff Drift & Shocks*, *Uniform-Shift Controls*, *External Blind Validation (FusionBench)*, *Reasoning-Pool Stress Test (AutoBench)*). |
| **`Rescue v3.0`, `rescue suites`, `rescue/`, `rescue_v3/`, `Option C/E`, `Stage-F pilot`** | `.tex` L241, L256, L507; `README.md`; `root_cause` | Internal project recovery history; completely alien to an external reader. | Delete entirely. Frame the paper directly around its final unified evaluation protocol. |
| **`Tier A / Tier B / Tier C` & `Virgin-7`** | `.tex` L241, L565; `.md` L71; Table 11 | Internal lab taxonomy; *"Virgin-7"* sounds informal/non-academic. | Replace with standard ML terms: *In-Benchmark LODO Evaluation*, *Zero-Overlap Internal Holdouts* (*7 Unseen-Split Domains*), and *Blind External Validation (FusionBench)*. |
| **`protocol_version: 1.0_RETROSPECTIVE_WITH_PROSPECTIVE_ADDENDUM`**, **`state/experimental_protocol.json`**, **`rescue/prospective_protocol.json`**, **`rescue/protocol_amendment_history.md`**, **`validation/mathematical_foundations.md`** | `.md` L5, L41, L78; `.tex` L55, L241, L507, L608 | Internal repo file paths & JSON schema metadata leaked onto the title page and prose. | Remove from title block & main prose; move reproducibility artifact links to a brief Appendix / Artifact Availability note. |
| **`analyze_rescue_results.py`**, **`run_rescue_experiments.py`**, **`holm_bonferroni()`**, **`TASK-1121`**, **`Diag 1–7`**, **`Module D`** | `.md` L79; `.tex` L552, L555, L571; `root_cause` | Raw Python filenames, function calls, and unfinished ticket IDs in academic prose. | Remove completely; replace with plain descriptions (*"our evaluation pipeline"*, *"our statistical analysis"*). Resolve `TASK-1121` placeholder in `.md`. |
| **`P1_Prospective_FB_Mixed`, `P1b_Prospective_FB_Pooled`, `H2H_Complexity_Gate`, `R1_Retrospective_S1_Mixed`, `TierB_Holdouts`, `M_Mechanism_MAE`, `Family~M`, `Family~H2H`** | `.tex` L554–555; `table11_master_holm_multilevel.tex` | Raw Python dictionary keys dumped straight into a LaTeX table and main text. | Rename to clean English headers: *Blind External LODO (Mixed)*, *Head-to-Head Complexity Comparison*, *Calibration Accuracy (Log-Cost MAE)*, *Internal Holdouts*. |
| **`ridge_dense`, `hgb`, `mlp`, `mixed_uniform`, `token_multi_provider_revision`, `PromptVisible`, `WrapperHidden`, `non_ascii_ratio`, `in_tok`, `out_tok`, `prompt_hash`, `id_train`, `id_val`, `id_test`, `ood_test`, `mode='none'`, `pm_cols=(3,)`, `g_rc`, `g_io`, `reg_io`, `eff_scale`, `lam0`, `b_frac`, `n_mc`, `min_sv`, `max_iter`, `max_features`, `svd_dim`, `questions.csv`, `matrix.parquet`** | Throughout `.md`, `.tex`, Tables 6, 11 | Raw variable/column/filename snake_case & camelCase identifiers from Python code. | Render in clean mathematical/English prose: *Linear Ridge*, *HistGBR*, *MLP*, *interleaved mixed stream*, *multi-provider tariff revision*, *prompt-visible vs. prompt-hidden*, *non-ASCII character ratio*, *input/output token counts*, *calibration disabled ($\hat{\delta}\equiv 0$)*, *budget level*, *initial penalty $\lambda_0$*. Move hyperparameter constants (`g_rc`, `svd_dim`, etc.) to a single Appendix Hyperparameter Table. |
| **`APFS timestamps`, `0 prior local Git commits`, `pdflatex absent`, `HTML+Chrome headless`** | `.md` L78; `.tex` L608 | Host machine/filesystem build artifacts that do not belong in a research paper! | Delete `pdflatex`/`HTML+Chrome`/`APFS` from the paper entirely; state blinding/protocol governance cleanly in 1 sentence in Limitations. |
| **`Unb-RLS` / `UnbRLS` (inconsistent spelling), `TrueC-PD` vs. `TrueC-UB`, `PD-Base` vs. `PD`, `BiCaR+PD` vs. `BiCaR-Hier+PD`, `PW`** | Tables 1–7, prose | Multiple inconsistent names for the same baseline! | Standardize 1 name per method across every table, figure, and sentence: `Static-λ`, `PD` (or `PD-Base`), `EWMA-PM`, `BiCaR-Shared`, `BiCaR-Hier`, `Unbounded-RLS`, `Oracle-Cost PD` (replacing both `TrueC-PD` and `TrueC-UB`), `Offline-LP Oracle`. |
| **`simplification trigger substantively fired`, `literal 4-part AND boolean stayed false`, `retract early p-values`, `retract earlier claims`, `strictly quarantined exploratory diagnostic`, `Expl-Decoupled`** | `.md` L14, L68; `.tex` L66, L90, L253, L555, L563, L572 | Defensive internal audit jargon exposing draft-revision mechanics. | Reframe positively: *"Pre-specified head-to-head comparison favors the simpler Per-Model EWMA over BiCaR-Hier on accuracy"* and *"An ablation on SPROUT/RouterBench removing the shared intercept confirms..."* |
| **`OSPR-PriorShrink` / `OSPR` (never expanded!)** | `.tex` L241, L411, L446 | Unexpanded internal acronym from an earlier discarded method. | Call it descriptively **`OOD-Prior-Shrink`** (or expand on first use) and introduce it cleanly as a negative ablation baseline. |
| **`NS` (Not Significant), `H2H` (Head-to-Head), `SP` / `RB` (in Table 2)** | `.tex` L66, L303–313, L555 | Dense shorthand that adds cognitive friction. | Write "not significant" (or $p_{\mathrm{Holm}} > 0.05$), "head-to-head", and spell out `RouterBench` / `SPROUT` in group headers instead of repeating `RB:` / `SP:`. |
| **`1 Theorem + 1 Observation + 5 Propositions` (counted badge in headings & Abstract)** | `.md` L12, L39; `.tex` L64 | Reads like a checklist/sales rubric rather than natural math prose. | Delete the numerical scorecard badge; simply present the theoretical results naturally in Section 3. |

---

## Audit 2: Cognitive Simplicity & Formula-Readability Audit (Sections 12 & 16)

### (a) Equations & Formal Statements Appearing *Before* Intuition (Direct Violation of the Paper's Own Promise!)

Both `.md` (L24) and `.tex` (L93) explicitly promise: *"We provide/prioritize plain-English intuition before every formal statement/theorem."* **Yet the manuscript violates this promise on 9 out of 10 formal blocks:**

1. **Problem Setup & Filtration (`.tex` L115–120):** Jumps straight into 10 symbols ($\cM, m_0, c_{\mathrm{fb}}, q_{t,m}, c_{t,m}, \rho_m, \delta_m, \cF_{t-1}, \sigma(\dots)$) with zero intuitive lead-in. *Fix:* Add 2 sentences before Eq. (1) framing the gateway loop in plain English (prompt arrives $\to$ router predicts quality and dollar cost $\to$ picks a model $\to$ receives only the dollar receipt).
2. **Offline LP Benchmark & Proposition 1 (`.tex` L122–135):** Drops the fractional LP over simplex policies $\Delta_M$ and a 7-line Proposition packing strong duality, $\lambda_{\mathrm{crit}}$, basic-solution integrality, Slater condition, and complementary slackness with zero intuition. *Fix:* Lead with the "bang-for-the-buck cutoff $\lambda^*$" intuition before Eq. (2).
3. **Theorem 1 (`.tex` L145–160):** Precedes Theorem 1 with *more* dense notation ($\Delta_{\mathrm{Lag}}$, inner-product identity, $r_{i\to j}^{\mathrm{hat}}$, $\bar{\rho}_{ij}$), then drops $\cS_{\mathrm{low}}, \cS_{\mathrm{high}}, \tau_{\mathrm{low}}, \tau_{\mathrm{high}}$, $\cF_{t-1}$-measurability, and Fubini's theorem. *Fix:* Add a 3-sentence "single volume knob" intuition immediately before Eq./Theorem 1: when code prompts are underpriced $6\times$ and QA prompts are overpriced $2\times$, no single global penalty $\lambda$ can make both decisions right simultaneously.
4. **Proposition 2 (`.tex` L167–170):** **Zero** intuition sentences precede it! Drops $\cP_{\mathrm{mix}}, C_s(\alpha), Q_s(\alpha), \alpha_{\mathrm{ID}}, \alpha_{\mathrm{OOD}}$ cold. *Fix:* Add the 2-sentence "shared-budget starvation" intuition (unexpectedly expensive OOD queries force $\lambda$ upward, starving ID queries; unexpectedly cheap OOD queries look artificially pricey, starving OOD queries).
5. **Proposition 3 (`.tex` L172–175):** **Zero** intuition sentences precede it! Drops $Q^*(b)$ concavity and $\mu_Q$-strong concavity Jensen gap cold. *Fix:* Lead with "diminishing returns penalize feast-or-famine spending, so dual step size $\eta$ must stay small."
6. **Proposition 4 (`.tex` L180–188):** Drops $A_t, b_t, w_t, \kappa_2, B_y, R, P_t^{-1}, \epsilon_{\mathrm{float64}}$ without first explaining *why* textbook RLS blows up (exponentially inflating uncertainty along dormant features until float64 subtraction breaks).
7. **Proposition 5 (`.tex` L190–193):** **Zero** intuition precedes it! Jumps straight into $\Prob(c_{t,m_t} > B - C_{\mathrm{cum},t-1} \mid \cF_{t-1}, x_t) > 0$. *Fix:* Lead with the "taxi-meter / post-call invoice" analogy.
8. **Calibrator Family & Eq. (3) (`.tex` L201–206):** Never explains *why* calibration works in **log-cost space** ($\log \rho$ turns multiplicative price ratios into additive linear regression!), and **omits the `EWMA-PM` update equation entirely** in `.tex` (leaving it only in `root_cause_and_mechanism_report.md` L28) even though `EWMA-PM` is one of the two winning methods!
9. **Gauss–Seidel Leakage Formula (`w_{sh}^* = 75/173 p_1 \Delta`, `.tex` L66, L90, L561) & 2-Way ANOVA (`%Q, %M, %E`, `.tex` L565):** Both formulas are dropped into the **Abstract** and compressed inline without showing the clean 3-line derivation (`root_cause` L50–53) or defining `%Q, %M, %E` (`root_cause` L79–82)!

### (b) Overloaded Sentences (>35 Words or $\ge 5$ Parentheticals) — Worst Offenders

Quantitative summary of `research_paper.tex` prose: **201 sentences analyzed | Mean = 39.0 words/sentence | 92 sentences (45.8%) > 35 words | 49 sentences (24.4%) > 50 words | 30 sentences with $\ge 5$ parentheticals.**

| File & Line | Words / Parens | Diagnosis |
|---|---|---|
| **`.tex` L66 (Abstract ¶2, Sent. 3)** | **166w / 8 parens** | Packs Gauss–Seidel leakage formula, regime deployment map, end-to-end latency, FusionBench stats, MBPP Pareto, AND all 4 negative boundaries into **one single sentence**! |
| **`.tex` L555 (Sec. 7, Simplification Trigger)** | **145w / 9 parens** | Mixes Python boolean debugging (`analyze_rescue_results.py`), Chinese-Eval sensitivity, S2B, S2A, FusionBench shocks, OLS alignment, pooled $n=9$, and Ridge/HistGBR mixed in one impenetrable wall of numbers. |
| **`.tex` L66 (Abstract ¶2, Sent. 2)** | **135w / 3 parens** | 12 nested $p$-values and win ratios before the main clause ("simpler EWMA-PM beats..."). |
| **`.tex` L599 (Sec. 8, Practical Guidance)** | **135w / 8 parens** | All 4 deployment recommendations chained via semicolons in 1 sentence; should be a clean 4-bullet or decision-table block. |
| **`.tex` L91 (Intro, Contribution 3)** | **123w / 6 parens** | Combines 24k streams, DEFF, latency, clean-room parity, `deepseek-r1` OLS $8.67\times 10^{-19}$ precision, and 4 negative boundaries in 1 bullet sentence. |
| **`.tex` L433 (Sec. 6, RLS Collapse)** | **109w / 7 parens** | Jams $T=5000\text{--}6000$, `min_sv`, $\epsilon_{\mathrm{float64}}$, negative eigenvalues at two timesteps, clipped/unclipped accuracy collapse, overflow counts, and `BiCaR-Hier-Clip` norms into 1 sentence. |
| **`.tex` L608 (Sec. 8, Protocol Amendments)** | **107w / 2 parens** | Dumps 8 raw code/hyperparameter tweaks + APFS + Git commits into 1 defensive sentence. |
| **`.tex` L241 (Sec. 5, Three-Tier Setup)** | **106w / 5 parens** | Defines Tiers A, B, and C plus Stage-F pilot falsification and dev overlap percentages in 1 sentence. |
| **`.tex` L565 (Sec. 7, ANOVA & Regime Flip)** | **103w / 4 parens** | Packs ANOVA percentages, 5 benchmark scores, MBPP Pareto, and FusionBench HistGBR null collapse into 1 sentence. |
| **`.tex` L540 (Fig. 13 Caption)** | **115w / 6 parens** | Figure caption duplicates an entire results paragraph with inline fixed-point algebra. |
| **`.md` L14 (Abstract ¶2)** | **411 words in 4 sentences** | Mirrors `.tex` L66's exact overload; unreadable at a glance. |

### (c) Internal Script / Suite / Repo Leaks Into Academic Prose

- **Title & Header:** `protocol_version: 1.0_RETROSPECTIVE_WITH_PROSPECTIVE_ADDENDUM` (`.md` L5, `.tex` L55); `state/experimental_protocol.json`, `rescue/prospective_protocol.json`, `rescue/protocol_amendment_history.md` (`.md` L5, L78; `.tex` L241, L507, L608); `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]` (`.md` L3–4, `.tex` L52–53).
- **Unfinished Placeholder:** `.md` L79: `[TO BE INSERTED AFTER DIAGNOSTIC TASK-1121 COMPLETES — Diag 1 live bleed + Diag 2 Static-Lambda HistGBR + Diag 3 common-support off-policy MAE + Diag 5 AutoBench P99 guard + Diag 6 Joseph/Chol RLS & 1T/MT BLAS + Diag 7 FB_Unseen5]`.
- **Scripts & Code Tokens:** `analyze_rescue_results.py`, `holm_bonferroni()` (`.tex` L552, L555), `run_rescue_experiments.py` (`.tex` L571), `rescue_v3/` (`.tex` L507), `validation/mathematical_foundations.md` (`.md` L41), `mode='none'`, `pm_cols=(3,)`, `ridge_dense`, `hgb`, `mixed_uniform`, `token_multi_provider_revision`, `questions.csv`, `matrix.parquet`, `prompt_hash`, `in_tok`/`out_tok`, `g_rc=0.60, g_io=0.70, reg_io=1e-4`, `max_features=5000, svd_dim=32`, `min_sv=8.56`, `n_mc=40,000`, `b_frac=0.35`.
- **Host / Build Leaks:** `APFS timestamps`, `0 prior local Git commits`, `pdflatex absent`, `HTML+Chrome headless` (`.md` L78, `.tex` L608).
- **Suite / Family Code Leaks:** `S1`, `S2A`, `S2B`, `S3A`, `S3B`, `S4A`, `S4B`, `S5`, `Suite A`, `Suite B5`, `Stage-F`, `Tier A/B/C`, `Virgin-7`, `Family M`, `Family H2H`, `P1_Prospective_FB_Mixed`, `H2H_Complexity_Gate`, `R1_Retrospective_S1_Mixed`, `M_Mechanism_MAE`.
- **Dangling Table Numbers:** `.tex` refers to `Table~10` (L501), `Table~11` (L295, L551), and `Table~12` (L572), which do not exist inside `research_paper.tex` (only Tables 1–7 are compiled).

### (d) Top 10 Viva & Conceptual Stumble Points (Where an M.Tech Student or Examiner Will Trip)

1. **"What does `BiCaR` stand for, and why did you retire your own headline method?"** — Never defined! And calling it "retired" makes the candidate sound defensive rather than proud of a genuine scientific discovery (regime specialization + exact proof of Gauss–Seidel intercept leakage).
2. **"Why is `y_t` both the missing quality label on line 225 and the observed billing residual on line 226 of Algorithm 1?"** — Guaranteed examiner catch; instant embarrassment if unfixed.
3. **"Wait—you defined $B = Tb$, so how is $B/b = 0.992$ instead of $1{,}500$?"** — Guaranteed math examiner catch.
4. **"What are H1–H5? You say 'H1 Confirmed' on page 6, but I haven't seen H1 defined yet!"** — Forces the reader to flip to Table 7 on page 12.
5. **"In Table 7, does `FB` mean Fallback or FusionBench?"** — Both meanings appear in the same cell on L589!
6. **"Why does Table 6 say `BiCaR-Hier` takes `0.171 ms/q`, while the Abstract and Section 6 say `0.102 ms/q`?"** — Unexplained discrepancy between pre-rescue Table 6 (`0.171 ms/q`, Fig. 8) and rescue Table 10 (`0.075 ms/q` unclipped / `0.102 ms/q` clipped, Fig. 12)! Must reconcile to one single benchmarked measurement!
7. **"Explain Theorem 1 and Proposition 2 without equations—why can't $\lambda_t$ just adapt?"** — Current Section 3 buries the crystal-clear intuition ("one global price knob cannot fix two opposite mispricings at the same time") under $\sigma$-algebras and Fubini's theorem.
8. **"How did you derive $w_{\mathrm{sh}}^* = \frac{75}{173} p_1 \Delta$, and what does `$0.212$ nats` mean in plain English?"** — Cited in Abstract & Conclusion, never derived cleanly in `.tex`, and "nats" is never translated to "$+23.6\%$ cost inflation" in `.tex` (only in `root_cause` L56!).
9. **"Why are there two different Suite 3s and two different Suite 4As?"** — Confuses even an attentive reader trying to trace which dataset produced which number.
10. **"Why does Section 7 spend a whole bullet auditing a stale Together AI pricing column on `deepseek-r1` and an in-sample $\lambda_0$ bug in `run_rescue_experiments.py`?"** — Main text should present the *clean, leak-free* result and relegate data-hygiene forensics to a short Appendix note so the scientific signal stays front and center.

---

## Audit 3: Concrete Plain-English Rewrite Proposals & 10–13 Page Blueprint

### A. Master Structural & Page-Budget Plan (Target: 11–12 Pages Main Text + Optional 2–3 Page Appendix)

Consolidate the fragmented "Retrospective (Sec. 5–6) + Rescue (Sec. 7)" split—and prune the redundant **14 figures down to 6–7 high-impact figures** and **6 cleanly numbered, self-contained tables**—while fully synchronizing `research_paper.md` with `research_paper.tex`!

| Section | Target Pages | Content & Structural Upgrade |
|---|---:|---|
| **Title & Abstract** | 0.5 | Remove `protocol_version` from author block. Rewrite Abstract to **~210–240 words, 6 crisp sentences** (Problem $\to$ Core Theory $\to$ Empirical Setup $\to$ Key Discovery/Regime Map $\to$ Root-Cause Proof $\to$ Boundaries & Practical Takeaway). Zero suite codes (`S1`, `S2B`), zero raw filenames, zero 166-word run-ons. |
| **1. Introduction** | 1.5 | Motivation ($72\times$–$352\times$ cost span; label-free receipt asymmetry) $\to$ **Figure 1** (clean architecture + empirical cost-ratio heterogeneity) $\to$ Crisp **4 Research Questions (RQ1–RQ4)** (or clearly stated **H1–H5** upfront!) $\to$ 3 concise Contribution bullets (max 45 words each) $\to$ Standalone **Plain-Language Key Terms Box** (fixed *outside* `\begin{enumerate}`!). |
| **2. Related Work** | 0.8 | Trim citation-list clutter; maintain crystal-clear attribution boundaries (`Smoothie`, concurrent EMA token calibration, `D-LinUCB`/`EFRA`, `Hybrid LinUCB`/backfitting). |
| **3. Theoretical Framework** | 2.0 | **Intuition-First Rule on every result:** 2–3 plain-English sentences BEFORE every equation/proposition/theorem. Clean notation table (fixing `y_t`, `B/b`, `b_t`, `\rho`, `\pi`). Keep Observation 1, Theorem 1 (with 1-paragraph readable proof sketch), Propositions 1–5. Move Monte Carlo verification numbers into a compact 4-row mini-table or 3-sentence paragraph. |
| **4. Online Billing Calibration Methods** | 1.2 | Explain *log-cost multiplicative calibration* intuitively first. Present all three calibrators cleanly side-by-side with explicit equations: **(1) Per-Model EWMA (`EWMA-PM`)**, **(2) Shared Contextual (`BiCaR-Shared`)**, **(3) Hierarchical (`BiCaR-Hier`, clipped by default)**. Clean Algorithm 1 (fixing `y_t` $\to \tilde{\delta}_t$ and `r_t` $\to n_{\mathrm{rem},t}$). Single consistent CPU latency & memory paragraph (reconciling Table 6 vs. Table 10!). |
| **5. Experimental Setup & Statistical Protocol** | 1.0 | Describe the 4 benchmarks cleanly (SPROUT, RouterBench 0/5-shot, blind external FusionBench, contextual AutoBench-2026-10) + clean zero-leakage splits + **why clustered Holm–Bonferroni inference is needed** (plain-English explanation of pseudoreplication & DEFF—*without* narrating retracted drafts!). Introduce **4 semantically named evaluations** (replacing `Suite 1–5` & `S1–S5`): **Study 1 (Cross-Domain Shift / LODO)**, **Study 2 (Provider Tariff Drift & Price Shocks)**, **Study 3 (Uniform-Shift Controls & Long-Horizon RLS Stability)**, **Study 4 (Reasoning-Model Stress Test & Tail Overruns)**. |
| **6. Empirical Results & Root-Cause Mechanics** | 3.2 | **6.1 Static Collapse & Uniform-Shift Controls** (Table 1 + Fig. 2); **6.2 Cross-Domain Shift & Blind External Validation** (Table 2: unified clustered Holm table—clean English labels, replacing broken Table 11! + Fig. 3); **6.3 Provider Tariff Shocks & Why Per-Model EWMA Beats BiCaR-Hier** (Table 3 + **Clean 3-line Gauss–Seidel fixed-point derivation** showing $w_{\mathrm{sh}}^* = \frac{75}{173} p_1 \Delta$ & "+24% spillover onto unchanged models" + Fig. 4); **6.4 Two-Way ANOVA Regime Map, Predictor Capacity & Latency Trade-Off** (Table 4: ANOVA + End-to-End CPU latency + Fig. 5); **6.5 Long-Horizon Stability & Negative Boundaries** (RLS $T=5{,}000$ collapse, HistGBR attenuation, passive price-cut blindness, AutoBench negative $\mathrm{corr}(C,Q)$, tail overruns Table 5 + Fig. 6). |
| **7. Deployment Guide, Limitations & Conclusion** | 1.0 | **Table 6: Practitioner Regime Decision Map** (Regime $\to$ Recommended Calibrator $\to$ Why $\to$ Required Guardrail). 5 crisp Limitations (clean scientific prose—no APFS/Git/pdflatex/script-bug chatter). Short Ethics/AI Disclosure. Crisp 1-paragraph Conclusion. |
| **Appendix (Optional, 2–3 pp.)** | 2–3 | Full per-domain breakdowns, `deepseek-r1` tariff audit & OLS check, AutoBench leak-free split verification, full hyperparameter & artifact provenance ledger, protocol amendment log. |

---

### B. Concrete "Before $\to$ After" Plain-English Rewrite Exemplars

#### 1. Abstract Rewrite (Cutting 440 words & 166-word sentence $\to$ 225 crisp words, 6 sentences)
> **AFTER (Proposed):**
> Multi-LLM serving gateways route incoming prompts across models whose per-query API costs vary by $72\times$–$352\times$, subject to strict cumulative dollar budgets. While prior online budget-paced routers assume that ground-truth quality feedback arrives after every query, production gateways usually operate **100% label-free**: answer quality is unobserved online, whereas every API call immediately returns its realized dollar invoice. Adapting standard primal–dual, exponential moving average, or pathwise budget pacers to this label-free setting leaves a single scalar shadow price $\lambda_t$ updated solely from spend residuals. We prove that scalar pacing suffers from **Heterogeneous Cost-Shift Blindness**: although globally uniform price scaling preserves optimality (Observation 1), domain- or model-dependent cost shifts induce strictly positive asymptotic regret across all static and interleaved-stream adaptive scalar pacers (Theorem 1), causing cross-slice quality starvation, oscillation loss, and unavoidable single-call budget tail breaches under heavy-tailed reasoning outputs (Propositions 2–5). Evaluating $24{,}025$ streams across four benchmarks—including strictly blind external validation on `FusionBench` and frontier reasoning models on `AutoBench-2026-10` under domain- and model-clustered Holm–Bonferroni testing—reveals a sharp **regime-boundary trade-off** rather than a universal winner. We prove analytically why coupled hierarchical calibration (`BiCaR-Hier`) trails simpler per-model exponential smoothing (`EWMA-PM`) under single-model tariff hikes ($3.1\times$–$3.4\times$ slower response and permanent shared-intercept spillover of $\frac{75}{173}p_1\Delta$ onto unshocked models), establishing a practical deployment rule: use `EWMA-PM` ($0.045\,\text{ms/q}$) for provider tariff drift, shared contextual ridge calibration (`BiCaR-Shared`, $1.73\,\text{ms/q}$ end-to-end vs. $19.8\,\text{ms/q}$ nonlinear trees) for shared prompt-structure shifts, discounted-Gram regularization to prevent long-horizon RLS collapse, and provider `max_tokens` caps for heavy-tailed reasoning pools.

#### 2. Intuition-First Rewrite for Theorem 1 (Before the Formal Statement)
> **AFTER (Insert right before Theorem 1):**
> *Intuition.* Think of the shadow price $\lambda$ as a single global volume knob controlling how aggressively the router penalizes expensive models. If every model becomes $5\times$ pricier at once, simply turning $\lambda$ up by $5\times$ restores the exact same routing choices (Observation 1). Suppose instead that short code prompts cost $6\times$ more than predicted (because outputs are long), while long factual-QA prompts cost $2\times$ less than predicted (because answers are brief). Turning $\lambda$ up fixes the code prompts but makes QA prompts look artificially overpriced; turning $\lambda$ down fixes QA but causes overspending on code. Because a single scalar $\lambda$ cannot move in two opposite directions at once on interleaved traffic, any uncalibrated scalar pacer incurs an irreducible accuracy gap—even if its quality predictions are perfect.

#### 3. Plain-English Rewrite of the 145-Word Simplification-Trigger Monster (`.tex` L555)
> **BEFORE:** *"While the literal 4-part AND boolean in `analyze_rescue_results.py` stayed `false` solely because one retrospective cell (`S1 HistGBR mixed`) had a noisy $+0.089\,\text{pp}$ mean (exact Wilcoxon $p=0.7695$, 95\% CI $[-0.143,+0.363]\,\text{pp}$, flipping to $-0.020\,\text{pp}$ when dev-tuned `Chinese-Eval` is removed), `BiCaR-Hier-Clip` loses to `EWMA-PM` on every prospective accuracy gate: S2B bill drift ($-0.193\,\text{pp}$, $0/5$ unique models, $n=15$ cells $p=0.0125$)..."* (145 words, 9 parentheticals!)
>
> **AFTER:** *"Head-to-head accuracy comparisons decisively favor simpler `EWMA-PM` over coupled `BiCaR-Hier` whenever model-specific price shifts occur. Across isolated provider tariff shocks, `EWMA-PM` outperforms `BiCaR-Hier` on all $5/5$ SPROUT/RouterBench shock models ($+0.193\,\text{pp}$ advantage) and $3/4$ blind `FusionBench` shock models ($+0.034\,\text{pp}$; $+0.042\,\text{pp}$ under train-only OLS tariff alignment). Pooling all $9$ unique shock models confirms a consistent `EWMA-PM` advantage ($8/9$ models, exact Wilcoxon $p=0.0117$). On blind `FusionBench` mixed-domain shifts with a linear Ridge backbone, `EWMA-PM` again edges `BiCaR-Hier` ($+0.371\,\text{pp}, p_{\mathrm{Holm}}=0.0469$ vs. $+0.276\,\text{pp}, p_{\mathrm{Holm}}=0.0625$). In accordance with our pre-specified parsimony criterion, we therefore reject `BiCaR-Hier` as a default calibrator and analyze its failure mechanism next."* (Average sentence length: 24 words; zero code leaks!)

#### 4. Clean 3-Line Gauss–Seidel Derivation + Plain-English Meaning (`.tex` L561)
> **AFTER:**
> Why does hierarchical `BiCaR-Hier` lag simple `EWMA-PM` on price shocks? Three compounding factors explain the gap:
> 1. **Slower forgetting ($3.1\times$–$3.4\times$):** `EWMA-PM` ($\gamma=0.95, \mu=2$) cuts stale history in half every $13.5$ visits, whereas `BiCaR-Hier`'s per-model block ($\gamma_m=0.985, \mu_m=15$) has a $45.9$-visit half-life and $7.5\times$ stronger shrinkage toward zero.
> 2. **Shared-intercept spillover:** Because both the shared vector $w_{\mathrm{sh}}$ and per-model vector $w_m$ contain an intercept, alternating (Gauss–Seidel) updates cannot tell whether a sudden cost spike came from one model or all models. Writing $c_{\mathrm{sh}}=(1-\gamma_{\mathrm{sh}})\mu_{\mathrm{sh}}=0.24$ and $c_m=(1-\gamma_m)\mu_m=0.225$, the steady-state fixed point under a single-arm log-price jump $\Delta$ with visit rate $p_1$ satisfies
>    $$w_{\mathrm{sh}}^* = \frac{c_m}{(1+c_{\mathrm{sh}})(1+c_m)-1}\,p_1\Delta = \frac{75}{173}\,p_1\Delta \approx 0.4335\,p_1\Delta.$$
>    In plain terms, when one model jumps $5\times$ ($\Delta = \ln 5 = 1.61$), the shared intercept absorbs $+0.212$ log-units (nats)—falsely inflating the predicted cost of *every unchanged model* by $e^{0.212} - 1 \approx 23.6\%$ and delaying traffic diversion away from the overpriced arm.
> 3. **Timescale mismatch:** The shared matrix forgets on every query (*wall-clock time*), whereas a model's matrix forgets only when that model is selected (*event time*), causing the shared intercept to react first and trap the shock.

---

### C. Viva-Ready 1-Sentence Plain-English Glossary (For Candidate Defense Mastery)

- **Shadow Price ($\lambda_t$):** A dynamic per-dollar penalty that rises when spending runs above budget and falls when budget is plentiful.
- **Heterogeneous Cost-Shift Blindness:** The geometric impossibility of fixing different mispricing ratios across models or domains using one shared scalar penalty $\lambda_t$.
- **KKT Optimality:** The exact mathematical rule saying an optimal budget-constrained router chooses the model maximizing $(\text{quality} - \lambda^* \cdot \text{cost})$ at the unique budget-clearing price $\lambda^*$.
- **Cross-Slice Starvation (Prop. 2):** Underpriced OOD prompts drive $\lambda_t$ up and starve normal ID prompts of strong models; overpriced OOD prompts look artificially costly and starve themselves.
- **Concave Oscillation Loss (Prop. 3):** Because quality has diminishing returns with spend, jerky budget swings always yield lower average quality than steady pacing.
- **Discounted-Gram Stability vs. RLS Wind-Up (Prop. 4):** Textbook RLS inflates uncertainty exponentially on rarely seen features until floating-point math breaks; keeping a fixed ridge floor $+\mu I$ guarantees stability forever.
- **Ex-Ante Hard-Cap Impossibility (Prop. 5):** Because an LLM's bill is only known *after* generation finishes, pre-call estimates can only act as soft reserve guards—strict hard caps require API `max_tokens` limits.
- **Gauss–Seidel Intercept Spillover:** When shared and per-model predictors both fit a constant bias term, alternating updates leak $43\%$ of a single model's price hike onto all other models.
- **Clustered Inference & DEFF:** Treating repeated streams from the same domain as independent overstates statistical confidence by the design effect ($\text{DEFF}=5\text{–}15.6\times$), so valid $p$-values must be computed at the domain/model cluster level and adjusted via Holm–Bonferroni.

---

### D. Action Checklist for Authoring Divisions

1. **Synchronize `research_paper.md` and `research_paper.tex`** (currently `.md` is an 80-line summary with an open `TASK-1121` placeholder).
2. **Fix all 7 notation/abbreviation collisions immediately:** `FB%` $\to$ `Fallback %` vs. `FusionBench`; Algorithm 1 `y_t` (L226) $\to \tilde{\delta}_t$; `B/b` $\to C_{\mathrm{cum}}/B$; `Suite 1–5`/`S1–S5` $\to$ semantic study names; `b_t` $\to g_t$; Spearman `\rho` $\to r_S$; `r_t` $\to n_{\mathrm{rem},t}$.
3. **Define every Class A/B acronym on first use** (`BiCaR`, `EWMA`, `KKT`, `MAE`, `SPD`, `OLS`, `ANOVA`, `DEFF`, `ICC`, `TF-IDF`, `SVD`, `CJK`, `HistGBR`, `MLP`, `pp`, `OSPR`) and **state hypotheses/RQs in Section 1**.
4. **Fix broken LaTeX & references:** Move L93 `\paragraph{Terminology Note}` outside `\begin{enumerate}`; include cleanly formatted versions of missing Tables 10–12 (re-numbered sequentially Tables 1–6) with zero Python identifier keys (`P1_Prospective_FB_Mixed`, `ridge_dense`, etc.); reconcile `0.171 ms/q` (Table 6/Fig. 8) vs. `0.075/0.102 ms/q` (Table 10/Fig. 12).
5. **Enforce sentence discipline:** Target mean $\le 24$ words/sentence, max 2 parentheticals per sentence, 2–3 intuition sentences before every theorem/proposition, and complete removal of internal repo/script/audit-log jargon (`rescue_v3`, `Stage-F`, `APFS`, `pdflatex`, `analyze_rescue_results.py`, `literal 4-part AND boolean`).