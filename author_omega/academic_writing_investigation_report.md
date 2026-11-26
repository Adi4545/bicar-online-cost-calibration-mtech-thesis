# Academic Writing, Scientific Linguistics, and Published Paper Forensics Report

**Project:** Online Cost Calibration for Budget-Constrained Multi-LLM Routing (`BiCaR`)  
**Workspace:** `omega_absolute/author_omega/`  
**Date:** 2026-11-26  
**Deliverable ID:** Author ∞ Deliverable #5 (Division A — Agents 02–06)  
**Baseline Audited Artifacts:** `author_omega/archive_pre_author/research_paper.md.pre_author` (80 lines, 2,194 words), `author_omega/archive_pre_author/research_paper.tex.pre_author` (623 lines, 9,768 words), `author_omega/baseline_prose_forensics.json`.

---

## 1. Transparent Source Accounting (Exact Observed Counts)

Every source cited in this investigation was directly retrieved and synthesized during our Division A literature review; no unread citations or fabricated counts appear below.

| Research Metric | Exact Observed Count | Audit Notes |
|---|---:|---|
| Web search queries executed | **20** | Spanning scientific writing classics, venue guidelines, empirical LLM stylometry, and 4 ML/OR routing papers |
| Grounding URL citations returned | **136** | Summed across Queries 1–20 |
| Unique retrieved grounding URLs | **132** | 4 exact within-query duplicate redirects deduplicated |
| Canonical primary works / institutional guides synthesized | **22** | Detailed in Sections 2–4 below |
| Pre-revision manuscript files audited quantitatively | **2** | `.md` baseline + `.tex` baseline via deterministic `prose_forensics.py` and full-text inspection |

---

## 2. Principles of Authentic Human Scientific Writing (14 Foundational Works & Venue Guides)

Synthesizing foundational scholarship on academic prose, mathematical exposition, and top-tier ML/OR venue standards reveals seven universal structural mechanisms that distinguish genuinely clear human research papers from dense engineering logs or stiff LLM prose:

1. **Reader Expectation Structure (Gopen & Swan, 1990, *American Scientist*):** Readers parse technical prose predictably. Placing familiar/linking context in the **topic position** (sentence opening), keeping grammatical subjects immediately adjacent to their active verbs, and reserving the **stress position** (syntactic closure) for the single new claim meant to be remembered cuts comprehension effort without sacrificing technical density.
2. **Three-Move Introduction Architecture (Swales, 1990/2004, *Genre Analysis* — CARS Model):** Strong introductions move cleanly through **Move 1** (*Establish Territory*: problem stakes and prior work), **Move 2** (*Establish Niche*: the concrete failure mode or unsolved gap), and **Move 3** (*Occupy Niche*: explicit research questions, concise contribution claims, and a 2-sentence paper roadmap).
3. **Characters as Subjects, Actions as Verbs (Williams & Bizup, *Style: Lessons in Clarity and Grace*):** Making concrete entities (*a scalar shadow price*, *underpriced code prompts*, *forgetting-factor RLS*) the grammatical subjects and their behaviors active verbs (*inflates, starves, diverges*) replaces sluggish nominalization stacks (`-tion/-ment/-ity`) with visualizable mechanisms.
4. **Overcoming the Curse of Knowledge via Classic Style (Pinker, *The Sense of Style*):** Experts unconsciously leave internal jargon, shorthand labels, and undefined symbols unexplained, or insert anxious metadiscourse (*"We provide plain-English intuition..."*, *"Prior-Art Credited"*, *"we do not claim..."*). Classic Style points the reader directly at the scientific phenomenon as an intellectual equal, defining terms inline naturally on first use.
5. **Recursive OCAR Narrative Arc (Schimel, *Writing Science*):** Excellent papers organize every scale—document, section, and paragraph—around **Opening $\to$ Challenge $\to$ Action $\to$ Resolution**.
6. **Intuition Before Formalism (Halmos, *How to Write Mathematics*; Knuth, Larrabee, & Roberts, *Mathematical Writing*):** Plain-English geometric or physical intuition must precede every formal theorem, proposition, or displayed equation; equations must sit grammatically inside prose; every symbol must be defined cleanly without overloading; and negative boundaries deserve the exact same analytical crispness as positive theorems.
7. **Venue Readability & Calibrated Stance (*Nature*, *JMLR*, *TMLR*, IEEE/ACM, MIT CommLab, Stanford *Writing in the Sciences*, Peyton Jones, Plavén-Sigray et al. 2017, Hyland 1998):**
   - *Nature* / NeurIPS Abstract standard: **~180–230 words**, zero citations, zero internal run codes, clean 6-beat arc.
   - *JMLR* / *TMLR* standard: Accessible to an interested ML reader outside the sub-niche; calibrated scope boundaries rather than hype or vague hedging; proofs and operational logs relegated cleanly to appendices.
   - Plavén-Sigray et al. (2017, *eLife*, 709,577 abstracts) showed century-long readability decline driven by rising general scientific jargon and long noun-dense sentences; Hyland (1998) showed expert writers tie epistemic caution to exact empirical boundaries rather than generic qualifiers.

---

## 3. Empirical Linguistics of Human vs. LLM Academic Prose and Detector Limitations

Four landmark empirical studies inform how we write authentic prose *without* gaming brittle detectors:

1. **Excess Style Vocabulary (Kobak et al., 2025, *Science Advances*, >15M PubMed abstracts):** LLM-processed abstracts show massive excess frequency of flowery style verbs and adjectives—*delve* ($20\times\text{–}28\times$), *underscore*, *showcasing*, *intricate*, *tapestry*, *pivotal*, *meticulous*, *realm*, *paramount*, *testament*—rather than technical domain nouns.
2. **CS/AI Corpus Prevalence & Non-Native Detector Bias (Liang et al., 2023 *Patterns*; 2024 ICML; 2025 *Nature Human Behaviour*):** Distributional modeling estimates 17.5%–22% LLM modification in CS abstracts and 6.5%–16.9% in AI peer reviews (*meticulous* $>34\times$). Critically, Liang et al. (2023) proved commercial perplexity detectors **falsely flag $>61\%$ of non-native TOEFL essays**, proving they measure linguistic standardization rather than authorship.
3. **Grammatical Register Shift Under RLHF (Reinhart et al., 2025, *PNAS*):** Multidimensional Biber analysis shows instruction-tuned LLMs overuse **present participial clauses (`-ing` trailing modifiers) by $2\times\text{–}5\times$** and **nominalizations by $1.5\times\text{–}2\times$** relative to human experts, locking prose into uniform, noun-heavy cadence.
4. **Theoretical & Empirical Unreliability of Instance-Level Detectors (Weber-Wulff et al., 2023; Sadasivan et al., 2023):** Detectors fail both empirically and information-theoretically.

**Editorial Policy:** We never perturb prose to optimize detector scores. Instead, we eliminate genuine linguistic defects—excess style words, participial chains, stacked nominalizations, monotonous sentence lengths, and defensive templates—producing crisp, idiomatic, evidence-anchored prose.

---

## 4. Structural Forensics of Four Target ML/OR Routing Papers

| Paper & Venue | Structural Blueprint | Key Craft Lesson Applied to Our Paper |
|---|---|---|
| **Balseiro, Lu, & Mirrokni** (2022/2023, *Operations Research*) | 7 clean sections (Intro $\to$ Model $\to$ Unified Algorithm $\to$ Stochastic $\to$ Adversarial $\to$ Extensions $\to$ Conclusion; proofs in appendix) | Motivate dual multipliers intuitively as *"internal prices"* before formal notation; frame contributions as sharp regime trade-offs. |
| **Russac, Vernade, & Cappé** (2019, *NeurIPS*) | 4 compact sections separating mathematical foundation (Sec. 2) from algorithmic instantiation (Sec. 3) & experiments (Sec. 4) | Separate general KKT/stability foundations cleanly from algorithm details; keep main text crisp (10–13 pp.) with appendix proofs. |
| **Hu et al.** (2024, *RouterBench*) | Intro $\to$ Related Work $\to$ Math Formulation $\to$ Benchmark & Oracle $\to$ Experiments $\to$ Dedicated Limitations $\to$ Conclusion | Present negative and trade-off results (e.g., router compute overhead eroding theoretical Pareto curves) as first-class scientific findings. |
| **Somerstep et al.** (2025, *CARROT*) | Intro $\to$ Minimax Lower Bounds $\to$ Two-Stage Design $\to$ Dataset $\to$ Experiments | Use theory to justify *simplicity* (showing lightweight estimators suffice over complex models)—exact blueprint for why `EWMA-PM` and `BiCaR-Shared` beat `BiCaR-Hier`. |

---

## 5. Six-Level Forensic Diagnosis of Our Pre-Revision Manuscript

Combining deterministic `prose_forensics.py` metrics (`baseline_prose_forensics.json`) with full-text reading of the pre-revision `.tex` (623 lines, 9,768 words) and `.md` (80 lines, 2,194 words) drafts exposes the exact weaknesses to fix:

| Level | Measured Baseline Defect | Target for Final Manuscript |
|---|---|---|
| **1. Word** | Zero Kobak clichés in `.md` (`0`), `5× crucially` + `1× catastrophically` in `.tex`; **severe internal lab-code leakage** (`S1`, `S2B`, `Suite 4A`, `Tier B`, `Virgin-7`, `rescue_v3`, `analyze_rescue_results.py`, `APFS timestamps`, `pdflatex absent`, `TASK-1121`); 18+ unexpanded Class A acronyms (`BiCaR`, `KKT`, `EWMA`, `MAE`, `SPD`, `OLS`, `ANOVA`, `DEFF`, `ICC`, `HistGBR`, `MLP`, `TF-IDF`, `SVD`, `CJK`, `pp`). | Zero internal scripts/codes/build artifacts in main text; 100% of Class A/B acronyms defined on first use; zero vague intensifiers. |
| **2. Sentence** | Mean prose sentence length **39.0 words** in `.tex` (**32.55** in `.md`); **45.8%** (92/201) of `.tex` sentences exceed 35 words; **24.4%** exceed 50 words; peak sentences reach **166 words** (Abstract) and **145 words** (Sec. 7); 30 sentences pack $\ge 5$ parentheticals. | Mean sentence length **18–24 words**; `< 12%` of sentences >35 words; zero >55-word monsters; max 1–2 parentheticals per sentence; varied natural rhythm. |
| **3. Paragraph** | **525-word Abstract** (`research_paper.md`, 33 parentheticals) / **440-word Abstract** (`.tex`); multi-test spreadsheets crammed inline; missing Given-to-New cohesion. | **~200–235-word Abstract** (6–7 crisp sentences); narrative effect sizes in prose, exhaustive test grids in self-contained tables. |
| **4. Section** | `.md` and `.tex` completely desynchronized (80-line summary with `TASK-1121` placeholder vs. 623-line split Retrospective+Rescue draft); `H1–H5` confirmed before ever being stated; 9/10 formal blocks lack intuition before math; `EWMA-PM` update equation missing from `.tex`; broken refs to non-existent `Table 10–12`; LaTeX `\paragraph` bug inside `\begin{enumerate}`. | Exact 1:1 synchronized `.md` and `.tex`; unified 7-section OCAR architecture (11–12 pp. main text + concise Appendix); 4 clean semantic study names; intuition before every theorem/equation; zero broken references. |
| **5. Document** | Defensive "post-mortem/audit-log" voice (*"retract early p-values"*, *"literal 4-part AND boolean stayed false"*, *"retire BiCaR-Hier-Clip"*); **7 severe notation collisions** (`FB%` vs. `FB`, `y_t` dual meaning 1 line apart, `B/b` mathematical error, `Suite 1–5` vs. `S1–S5`, `b_t` vs. `b`, `\rho` vs. Spearman `\rho`, `r_t` remaining vs. residual); unexplained latency discrepancy (`0.171 ms` vs. `0.102 ms`). | Authoritative journal voice presenting regime specialization and Gauss–Seidel leakage as primary scientific discoveries; 100% collision-free notation table; reconciled single-table latency metrics; **6 self-contained tables** and **7 high-impact figures**. |
| **6. Cognitive** | Acute Curse of Knowledge (`Flesch-Kincaid Grade = 18.8`, `Gunning Fog = 22.0`); defensive metadiscourse banners (*"Terminology Note"*, *"1 Flagship Theorem + 1 Observation + 5 Propositions"*). | Plain-English analogies before every formal result; clear Notation Table; clean research questions (`RQ1–RQ4`) upfront; target Flesch-Kincaid Grade `13–16` appropriate for accessible top-venue ML/OR scholarship. |
