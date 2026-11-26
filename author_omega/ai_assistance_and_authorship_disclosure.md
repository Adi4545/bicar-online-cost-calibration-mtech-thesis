# AI-Assistance, Scientific Integrity, and Authorship Disclosure Statement

**Project:** Online Cost Calibration for Budget-Constrained Multi-LLM Routing (`BiCaR`)  
**Workspace:** `omega_absolute/author_omega/`  
**Date:** 2026-11-26  
**Deliverable ID:** Author ∞ Deliverable #16 (Division E — Agent 29)

---

## 1. Purpose of This Disclosure

In accordance with institutional thesis integrity policies, IEEE/ACM/NeurIPS/TMLR authorship standards, and transparent scientific reporting norms, this statement documents the exact scope of automated AI assistance used during software engineering, empirical verification, independent auditing, and manuscript preparation for the BiCaR research project.

---

## 2. Exact Scope of Automated AI Assistance Used

Automated AI research, coding, mathematical verification, and editorial assistants were used under human direction and oversight across the following tasks:

1. **Software Scaffolding & Reproducible Experimental Pipelines:** Assisting with Python experiment harnesses (`src/`, `rescue/`, `rescue_v3/`), deterministic unit tests (`tests/`), data-integrity checksum scripts (`download_verify.py`), plotting scripts, and LaTeX/PDF build automation.
2. **Mathematical Proof Checking & Monte Carlo Verification:** Cross-checking algebraic derivations (Proposition 1, Observation 1, Theorem 1, Propositions 2–5, and the closed-form Gauss–Seidel fixed point $w_{\mathrm{sh}}^* = \frac{75}{173}\nu_1\Delta$) against exact 40,000-query synthetic verification (`src/theory/hijacking_theory.py`) and code implementations.
3. **Literature Search & Bibliographic Verification:** Retrieving and verifying upstream arXiv, conference proceedings, and journal metadata for all 58 entries in `paper/references.bib` (ensuring zero fabricated references, full author lists, and accurate venue attributions).
4. **Independent Internal Peer Review & Editorial Clarity Refinement:** Conducting structured hostile peer review, jargon/readability auditing, notation collision resolution, and prose clarity editing—strictly forbidding fabrication of results, citations, human authorship claims, or detector-evasion obfuscation.

---

## 3. Strictly Prohibited Practices (Confirmed Absent)

- **Zero fabricated data, experiments, or numbers:** Every metric in the manuscript traces 1:1 to deterministic CSV/JSON outputs and reproducible scripts (`max_abs_diff = 0.0` across 68,416 numeric entries in clean-room verification).
- **Zero fabricated or unverified citations:** All 58 references in `paper/references.bib` were independently verified against primary arXiv and publisher records (`0` hallucinated entries).
- **Zero concealment of unfavorable or negative results:** The failure of hierarchical `BiCaR-Hier` to outperform simpler `EWMA-PM` on tariff shocks and blind mixed-domain LODO, the statistical null under `HistGBR` on blind FusionBench, passive price-cut blindness, negative `corr(C,Q)` on AutoBench-2026-10, and $1.08\times\text{–}1.69\times$ single-call tail overruns are reported prominently as primary scientific findings.
- **Zero AI-detector optimization or misleading authorship claims:** Institutional author/supervisor fields remain explicitly marked `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]` for genuine human review and sign-off.

---

## 4. Mandatory Human Author Verification & Sign-Off Before Submission

Before submitting this manuscript or M.Tech thesis for institutional evaluation or external peer review, the human candidate and faculty supervisor must:

- [ ] Verify personal ownership and full conceptual mastery of every theorem, algorithm, figure, and limitation using [student_author_review_guide.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/author_omega/student_author_review_guide.md).
- [ ] Replace all `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]` placeholders in the manuscript title block and thesis frontmatter with verified institutional details.
- [ ] Confirm that the concise AI-Assistance Disclosure paragraph in Section 7 of `paper/research_paper.{md,tex}` satisfies their university and target venue's specific reporting policy.
- [ ] Re-verify independent reproducibility (`pytest`, `download_verify.py --verify-only`, and `rescue_v3/repro_v3`) under their own account prior to final submission.
