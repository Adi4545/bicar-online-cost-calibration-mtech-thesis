# Evidence-Based Academic Writing Style Guide for the BiCaR Manuscript

**Project:** Online Cost Calibration for Budget-Constrained Multi-LLM Routing (`BiCaR`)  
**Workspace:** `omega_absolute/author_omega/`  
**Date:** 2026-11-26  
**Deliverable ID:** Author ∞ Deliverable #6 (Division A — Operational Rulebook)

This guide operationalizes the 22 canonical writing, linguistics, and ML/OR publication sources synthesized in [academic_writing_investigation_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/author_omega/academic_writing_investigation_report.md) into **12 concrete rules** (two per linguistic level). Every rule specifies its evidence base, rationale, exact manuscript application, a verbatim before/after quote from our pre-revision draft, and its scope limitation.

---

## Level 1: Word Choice & Terminology

### Rule 1 — Lexical Hygiene & Anti-RLHF-Tic Discipline (Without Gaming Detectors)
- **Sources:** Kobak et al. (2025, *Science Advances*); Liang et al. (2023, 2024, 2025); Reinhart et al. (2025, *PNAS*); Plavén-Sigray et al. (2017, *eLife*); Weber-Wulff et al. (2023); Sadasivan et al. (2023).
- **Finding:** LLM-heavy prose spikes decorative style words (*delve, underscore, pivotal, intricate, tapestry, realm, meticulous, seamlessly*), trailing `-ing` participial clauses ($2\times\text{–}5\times$), and nominalizations ($1.5\times\text{–}2\times$), while AI detectors falsely flag $>61\%$ of non-native writers.
- **Application:** Keep zero banned style clichés; scrub `crucially` (`5×` in pre-revision `.tex`) and `catastrophically` (`1×`); cut vague modifiers (*broadly, substantively, clean, sharp*) whenever a concrete number or mechanism already carries the meaning. Never artificially scramble syntax for detectors.
- **Before (`.tex` L66):** *"Although contextual billing calibration broadly lowers log-cost MAE across domain families ... our locked simplification trigger substantively fired on accuracy ... and establish a clean regime-boundary deployment map ... and recognize four sharp negative boundaries."*
- **After:** *"Although contextual calibration reduces log-cost error across most domain families, simpler per-model EWMA (`EWMA-PM`) beats hierarchical calibration (`BiCaR-Hier`) on routing accuracy under both tariff shocks and blind mixed-domain shifts. These outcomes define a two-regime deployment guide and four explicit failure boundaries."*
- **Limitation:** Do not replace legitimate technical terms (e.g., *robust* in optimization or *crucial* when flagging a pivotal proof step) with awkward synonyms.

### Rule 2 — Purge Internal Lab Codes, File Paths, and Typographic Clutter
- **Sources:** Pinker (*The Sense of Style*); *JMLR* Reviewer Guidelines; MIT CommLab.
- **Finding:** Internal experiment IDs, Python filenames, host build logs, and monospace backtick overload force external readers to decode private project folklore.
- **Application:** Replace `Suite 1–5`/`S1–S5`, `Tier A/B/C`, `Virgin-7`, `Stage-F`, `Rescue v3.0`, `analyze_rescue_results.py`, `APFS timestamps`, and `pdflatex absent` with four clean semantic study names (**Study 1: Cross-Domain Shift (LODO)**, **Study 2: Provider Tariff Drift & Shocks**, **Study 3: Uniform-Shift Controls & Long-Horizon Stability**, **Study 4: Frontier Reasoning Stress Test & Tail Overruns**). Move repository provenance to a concise Appendix note.
- **Before (`.md` L71):** *"Leads `S1 Ridge Pooled` (`+0.225 pp`, `7/10`, `p=0.0273`), blind `FusionBench Ridge Pooled` (`+0.223 pp`, `8/8`, `p_Holm=0.0469`), `Tier B Holdouts` (`+0.323 pp`, `8/10`, `p=0.0137`; Virgin-7 `+0.414 pp`, `6/7`, `p=0.0469`)."*
- **After:** *"With a linear Ridge backbone, `BiCaR-Shared` improves pooled LODO accuracy across both SPROUT/RouterBench (+0.23 pp across 7 of 10 domains) and blind FusionBench (+0.22 pp across all 8 domains, $p_{\mathrm{Holm}} = 0.047$). On strict zero-overlap holdouts, gains reach +0.32 pp across 8 of 10 domains (+0.41 pp on the 7 never-seen domains)."*
- **Limitation:** Short, defined acronyms (`LODO`, `MBPP`, `EWMA-PM`) remain valuable in tables and captions after first-use expansion.

---

## Level 2: Sentence Craft

### Rule 3 — Enforce Topic-to-Stress Architecture & Target 18–25 Words per Sentence
- **Sources:** Gopen & Swan (1990, *American Scientist*); Plavén-Sigray et al. (2017, *eLife*).
- **Finding:** Readers anchor on familiar context at the sentence opening, expect the verb immediately after the subject, and retain the single new claim placed at the sentence end. Sentences over 40 words overload working memory.
- **Application:** Split every 45–166-word sentence from the baseline draft. Place the grammatical subject and active verb in the first 10–12 words; end each sentence on its strongest quantitative or mechanistic point.
- **Before (`.tex` L66 — 78 words before verb finishes):** *"Across 24,025 prospective and multi-split streams plus 1,360 retrospective post-pilot runs spanning SPROUT-o3mini (43,012 prompts, 14 LLMs), RouterBench 0-shot/5-shot (36,481 prompts, 11 LLMs; 26,802 aligned pairs), blind prospective FusionBench (6,286 untouched prompts, 20 LLMs, 14 domains), and contextual AutoBench-2026-10 (N=201 raw-text prompts, 20 Oct-2026 LLMs), we evaluate..."*
- **After:** *"We evaluate three sub-millisecond, receipt-only calibrators—per-model `EWMA-PM`, shared contextual `BiCaR-Shared`, and hierarchical `BiCaR-Hier`—alongside token-receipt baselines across 25,385 routing streams. Our evaluation spans four public benchmarks, including strictly blind external validation on FusionBench and frontier reasoning models on AutoBench-2026-10."*
- **Limitation:** Vary sentence length naturally (mixing crisp 12-word takeaways with 28-word explanatory sentences) to avoid choppy cadence.

### Rule 4 — Unpack Nominalizations into Concrete Characters and Active Verbs
- **Sources:** Williams & Bizup (*Style*); Reinhart et al. (2025, *PNAS*); Stanford *Writing in the Sciences*.
- **Finding:** Noun chains (*starvation, oscillation loss, soundness closure, impossibility*) obscure agency and produce dense, bureaucratic prose.
- **Application:** Name the concrete actor (*a scalar shadow price*, *underpriced code calls*, *forgetting-factor RLS*) as subject and state what it physically does before introducing the formal label.
- **Before (`.md` L12):** *"globally uniform multiplicative scaling is scalar-invariant (Observation 1), whereas heterogeneous realized-to-predicted billing ratios $\rho_m(x)$ trigger strictly positive asymptotic KKT regret ... symmetric cross-slice ID/OOD starvation (Proposition 2), and concave-frontier oscillation loss (Proposition 3)."*
- **After:** *"If every model's cost scales by the same global factor, rescaling $\lambda_t$ preserves optimal routing exactly (Observation 1). When cost ratios $\rho_m(x) = c_m(x)/\hat{c}_m(x)$ differ across models or domains, however, any static or interleaved-stream scalar pacer forfeits strictly positive asymptotic accuracy (Theorem 1). Underpriced out-of-distribution calls drive $\lambda_t$ upward and starve in-distribution queries—and vice versa (Proposition 2)—while aggressive dual steps push spending into oscillations that erode accuracy along the concave quality–budget frontier (Proposition 3)."*
- **Limitation:** Keep standard mathematical primitives (*concavity, regularization, duality*) intact; target multi-word abstract noun clusters instead.

---

## Level 3: Paragraph Architecture

### Rule 5 — Separate Effect-Size Narrative from Inferential Parenthetical Stacks
- **Sources:** IEEE/ACM Presentation Standards; *Nature* Abstract Guidelines; Plavén-Sigray et al. (2017).
- **Finding:** Stuffing 6–12 parenthetical $p$-values, counts, and CIs into a single prose sentence makes the argument unreadable.
- **Application:** Keep a soft ceiling of **1–2 parentheticals per prose sentence**. State direction, effect size, and primary Holm-adjusted $p$-value cleanly in prose; place full cluster tables, CIs, and sensitivity slices in Tables 1–6.
- **Before (`.tex` L555 — 145 words, 9 parentheticals):** *"While the literal 4-part AND boolean in `analyze_rescue_results.py` stayed `false` solely because one retrospective cell (`S1 HistGBR mixed`) had a noisy $+0.089\,\text{pp}$ mean (exact Wilcoxon $p=0.7695$, 95\% CI $[-0.143,+0.363]\,\text{pp}$, flipping to $-0.020\,\text{pp}$ when dev-tuned `Chinese-Eval` is removed), `BiCaR-Hier-Clip` loses to `EWMA-PM` on every prospective accuracy gate..."*
- **After:** *"Head-to-head accuracy comparisons consistently favor simpler `EWMA-PM` over coupled `BiCaR-Hier` whenever model-specific price shifts arise (Table 3). Across isolated tariff shocks, `EWMA-PM` beats `BiCaR-Hier` on all 5 SPROUT/RouterBench shock models (+0.193 pp) and 3 of 4 blind FusionBench shock models (+0.034 pp; +0.042 pp after train-only tariff alignment), winning 8 of 9 unique shock models overall (exact Wilcoxon $p = 0.012$). On blind FusionBench mixed-domain routing with a Ridge backbone, `EWMA-PM` also leads `BiCaR-Hier` (+0.371 pp, $p_{\mathrm{Holm}} = 0.047$, versus +0.276 pp, $p_{\mathrm{Holm}} = 0.063$)."*
- **Limitation:** Always retain the primary headline effect size and cluster $p$-value inline so skimming readers can verify statistical rigor immediately.

### Rule 6 — Motivate Every Theorem, Proposition, and Equation in Plain English First
- **Sources:** Halmos (*How to Write Mathematics*); Knuth, Larrabee, & Roberts (*Mathematical Writing*); Balseiro et al. (*Operations Research*).
- **Finding:** Presenting symbolic definitions before physical intuition forces readers to reverse-engineer why the math exists.
- **Application:** Open every formal block in Sections 3 and 4 with 2–3 plain-English sentences (*Intuition:*), follow with the formal statement using collision-free notation, and close with a 1-sentence operational takeaway.
- **Before (`.tex` L148):** Drops directly from $\Delta_{\mathrm{Lag}}$ and $r_{i\to j}^{\mathrm{hat}}$ into Theorem 1 with $\mathcal{S}_{\mathrm{low}}, \mathcal{S}_{\mathrm{high}}, \tau_{\mathrm{low}}, \tau_{\mathrm{high}}$.
- **After:** Lead with the "single global volume knob" analogy (code prompts cost $6\times$ more than predicted while factual QA prompts cost $2\times$ less; turning $\lambda$ up fixes code but over-penalizes QA, and turning $\lambda$ down does the reverse) *before* introducing $\mathcal{S}_{\mathrm{low}}$ and $\mathcal{S}_{\mathrm{high}}$.
- **Limitation:** Keep plain-English lead-ins tight (2–3 sentences) and place lengthy proof algebra in Appendix A so Section 3 stays within ~2 pages.

---

## Level 4: Section Design

### Rule 7 — Target a 200–230 Word Abstract & Complete Swales's 3-Move CARS Introduction
- **Sources:** *Nature* Summary Guidelines; Swales (1990/2004, CARS); Peyton Jones; Russac et al. (*NeurIPS* 2019).
- **Finding:** Abstracts above ~250 words bury the thesis; introductions without explicit research questions and a paper roadmap disorient reviewers.
- **Application:** Replace the 440–525-word baseline Abstract with a crisp **~215-word, 6-sentence Abstract** (Problem $\to$ Label-Free Gap $\to$ KKT Theory $\to$ Empirical Scope $\to$ Mechanistic Simplification Discovery $\to$ Deployment Map & Boundaries). Close Section 1 with explicit Research Questions (`RQ1–RQ4`), 3 concise contribution bullets ($\le 45$ words each), and a 2-sentence roadmap.
- **Limitation:** Secondary corpus statistics and exact constants move out of the Abstract into Sections 3–5 and Table 1.

### Rule 8 — Structure Related Work Around Assumption Axes, Not Name Lists
- **Sources:** Swales (1990); MIT CommLab; Hu et al. (2024); Russac et al. (2019).
- **Finding:** Dumping 14 method names into one sentence signals superficial literature coverage.
- **Application:** Organize Section 2 into three assumption-driven subsections—(1) Offline & uncertainty-calibrated routers (frozen multipliers), (2) Online budget-paced BwK & concurrent receipt trackers (feedback vs. calibration axes), and (3) Regularized RLS & additive backfitting (explicit prior-art attribution)—supported by a compact positioning table.
- **Limitation:** Verify every grouped citation against its actual paper claims (Audit Deliverable #9) so grouping never distorts prior work.

---

## Level 5: Document Architecture

### Rule 9 — Frame Negative & Simplification Discoveries as Primary Scientific Contributions
- **Sources:** Halmos; Hu et al. (*RouterBench* 2024); Somerstep et al. (*CARROT* 2025); *TMLR* Editorial Standards.
- **Finding:** Discovering *why* a simpler method beats a richer hierarchical model—with an exact closed-form proof—is high-impact science when written cleanly rather than as an apologetic self-retraction.
- **Application:** Present the failure of coupled `BiCaR-Hier` relative to `EWMA-PM` as a central mechanistic contribution (*Hypothesis $\to$ Reversal $\to$ Exact Gauss–Seidel Leakage Derivation $\to$ Deployment Rule*). Document pre-specified parsimony criteria and protocol amendments transparently in Methods/Appendix without self-defeating "audit-log" phrasing.
- **Limitation:** Honesty requires preserving every unfavorable result and protocol disclosure cleanly—never glossing over the noisy S1 HistGBR cell or the retrospective vs. blind external distinction.

### Rule 10 — Maintain a Taut 11–12 Page OCAR Main Paper with Clean Appendix Offloading
- **Sources:** Schimel (*Writing Science*); Balseiro et al. (2022/2023); Russac et al. (2019); *JMLR*/*TMLR*.
- **Finding:** Keeping main text focused on the core OCAR arc while placing full proofs, per-domain spreadsheets, data-hygiene forensics (`deepseek-r1` OLS, AutoBench split audit), and hyperparameter tables in Appendices produces far stronger peer reviews.
- **Application:** Synchronize `.md` and `.tex` 1:1 across 7 main sections (**~11–12 pages, 6 self-contained tables, 7 high-impact figures**) plus concise Appendices A–C (Proofs & MC Checks, Forensic Sensitivity & Protocol Governance, Full Hyperparameters & Reproducibility).
- **Limitation:** Every material limitation or data-hygiene verification in the Appendix must still be signposted in one clear main-text sentence.

---

## Level 6: Cognitive Clarity & Scientific Stance

### Rule 11 — Replace Vague Hedging with Exact Scope Conditions
- **Sources:** Hyland (1998); *TMLR* Calibration Criteria; Balseiro et al. (2022/2023).
- **Finding:** Generic hedges (*may, suggests, broadly*) blur claims; stating the exact physical variable governing success vs. null effect turns negative results into actionable predictive laws.
- **Application:** State every regime and all four negative boundaries as **Condition $\to$ Observed Outcome $\to$ Physical Mechanism**, always accompanying null findings with cluster sample size ($n=8$, $N=201$) to avoid the absence-of-evidence equivalence fallacy.
- **Limitation:** Distinguish confirmatory blind external tests from exploratory meta-analyses and retrospective ablations explicitly.

### Rule 12 — Write in Classic Style: Eliminate Defensive Metadiscourse
- **Sources:** Pinker (*The Sense of Style*); Williams & Bizup (*Style*).
- **Finding:** Banners announcing clarity (*"Terminology Note for First-Principles Readers"*, *"1 Flagship Theorem + 1 Observation + 5 Propositions"*, *"we do not claim"*) interrupt scientific immersion and project insecurity.
- **Application:** Weave 4–8 word inline definitions on first appearance (*ex-ante*, *ex-post*, *shadow price*, *LODO*, *nats*) and place a crisp **Notation Summary Table** at the start of Section 3. Credit prior art (`D-LinUCB`, `EFRA`, `Smoothie`, concurrent EMA calibration) matter-of-factly in active prose.
- **Limitation:** Keep required formal ethics/AI-assistance disclosures and institutional candidate placeholders clearly separated in the final section and author block.
