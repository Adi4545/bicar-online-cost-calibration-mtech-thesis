# AI-Assistance Disclosure, Authorship & Citation Hygiene Audit (`U52`, `U53`, Bib Hygiene)

**Audit Authority:** `PROJECT OMEGA INFINITY` / Department A (`A009`, `A010`)
**Cross-References:** `Project_Omega_Final_Review.pdf` (`U47`, `U48`, `U52`, `U53`), `BiCaR_scientific_audit.md` (§A, §E, §N), `author_omega/`, `omega_inf_v4/reports/`, `thesis/`, `paper/`, `synopsis/`, `viva/`, `literature/`, `validation/`

---

## 1. `U52` — Sole-Authorship Declaration vs. Multi-Agent Execution (**CONTRADICTED / CRITICAL PROCESS RISK**)

### 1.1 Observed Multi-Agent Execution Reality
- `omega_inf_v4/reports/final_decision_report_v4.md:129` states explicitly: *"All implementation and experiments were executed by the multi-agent swarm (never misrepresented as hand-coded by the student)."*
- `omega_inf_v4/config/research_state_registry_v4.json:411-586` logs an autonomous coordinator + 10-worker multi-agent swarm (`Div A–G, XII`, Roles `01–48`) writing all `v4` source modules, experiments, statistical analyses, and verification reports.
- `state/quality_gates.json:10,24` logs earlier multi-agent execution (`A01–A16` + Wave 1/2 reviewers) on `main`.
- `PROJECT_OMEGA_INFINITY/00_EXECUTION_STATE/agent_registry.json` documents the 100-agent (`A001–A100`) remediation/verification swarm inside `PROJECT_OMEGA_INFINITY/`.

### 1.2 Contradicting Declarations Still Present in Submission Artifacts
| Document & Lines | Current Wording / Defect | Integrity Conflict |
|---|---|---|
| `thesis/mtech_thesis.md:26,40,42` | *"original research work carried out under my/our supervision"*; *"represents my own bonafide research work"*; AI minimized to *"AI-assisted research and verification tools"* | Direct contradiction with 100% autonomous multi-agent execution of code and experiments |
| `thesis/appendices.md:142` | *"assistants ... used throughout software scaffolding, statistical repair, and manuscript synchronization under strict human oversight"* | Understates autonomous multi-agent implementation, experiment execution, and prose drafting |
| `author_omega/ai_assistance_and_authorship_disclosure.md:5,18-23,40-43` | Dated `2026-11-26`; lists only `src/`, `rescue/`, `rescue_v3/` under *"human direction and oversight"*; all `4` sign-off checkboxes `[ ]` blank | Omits `path_b`, `omega_inf_v2`, `omega_inf_v3`, `omega_inf_v4`, and `PROJECT_OMEGA_INFINITY`; unsigned |
| `paper/research_paper.tex:631-632`, `paper/research_paper.md:416-418`, `synopsis/research_synopsis.md:110` | Repeat *"assistants ... for software scaffolding"* phrasing | Zero disclosure of multi-agent experimental and drafting execution |
| `README.md:1-45` | No authorship or AI-assistance disclosure section | Unattributed automated artifact generation |
| All candidate/supervisor fields (`thesis/mtech_thesis.md:14-47,53`, `paper/research_paper.tex:26,55-56`, `synopsis/research_synopsis.md:6-12,93,101-110`, `viva/viva_presentation.md:27-30,227-228`) | Unpopulated `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]` placeholders | Blocks institutional submission |

---

## 2. `U53` — Viva Readiness & Student-Ownership Gap (**CRITICAL DEFENCE RISK**)

1. **Stale `Option 2` Scope Across All Viva & Study Materials:**
   - `viva/viva_presentation.md` (`L1–238`), `viva/viva_question_bank.md` (`Q001–Q155`, `L1–543`), `viva/research_defence_handbook.md` (`L1–91`), `learning_guide/paper_explanation_guide.md` (`L1–65`), and `author_omega/student_author_review_guide.md` (`2026-11-26`, `L5`) are frozen at `v1`/`rescue_v3` (`Option 2`).
   - They omit every `v2`–`v4` and audit finding: `EWMA-PM` TOST null (`+0.07` to `+0.09 pp`), `E_Q_Proxy` `68.5%` target-label leakage retraction, `ExtraTreesRegressor` outlier concentration (`RB:MBPP`, `SPROUT:GPQA`), `G11` `horizon_sqrt` vs `pd_fixed(0.002)` equivalence (`p_TOST=2.41e-14`), `G25` `id_val` calibration harm, `G27` probe break-even failure, `OfflineLP` infeasibility/tie bugs, and `TrainP99` soft-guard breaches.
2. **Missing `v4` Oral Defence Pack:**
   - `acceptance_gates_G01_G30_v4.md` (`G30 PASS`) relies solely on `minimal_reference_v4.py` (`212` lines) and `code_understanding_checklist_v4.md` (`L1–70`); zero `v4` slides, updated Q&A bank, or oral defence script exist.
3. **Unchecked Human Ownership Gates:**
   - All `4` sign-off checkboxes in `author_omega/ai_assistance_and_authorship_disclosure.md:40-43` and all `12` checkboxes in `author_omega/student_author_review_guide.md:23-78` remain unchecked (`[ ]`).
   - Candidate-account independent re-execution of `pytest` and `reproduce_v4.py` has not been verified (`BiCaR_scientific_audit.md:15,36`).

---

## 3. Citation-Hygiene Audit (`arXiv:2604.09613`, `arXiv:2011.10124`, CI Blind Spots)

### 3.1 Active Violations of the `arXiv:2604.09613` Ban (**CONTRADICTED**)
`final_decision_report_v4.md:94`, `acceptance_gates_G01_G30_v4.md:52` (`G20`), `scientific_novelty_matrix_v4.md:7-8,61`, `omega_inf_v3/reports/novelty_investigation_matrix_v3.md:11-13`, and `omega_inf_v2/reports/literature_and_novelty_destruction.md:22-24` strictly ban withdrawn duplicate **`arXiv:2604.09613`** and mandate canonical **`arXiv:2604.08075`** (*Dual-Pool Token-Budget Routing for Cost-Efficient and Reliable LLM Serving*, Liu et al., 2026). Yet **`9` active violations** remain on disk:
1. `paper/references.bib:465-472` (`Chen2026PoolRouting`, `eprint = {2604.09613}`)
2. `paper/references_clean_pool.bib:465-472` (`eprint = {2604.09613}`)
3. `paper/research_paper.tex:115,134` (`\citet{Chen2026PoolRouting}`, `\citep{Chen2026PoolRouting}`)
4. `paper/research_paper.md:57,68,513` (`Ref [42]`, `arXiv:2604.09613`)
5. `thesis/mtech_thesis.md:1376` (`Ref [61]`, `arXiv:2604.09613`)
6. `synopsis/research_synopsis.md:41,120` (`Ref 5`, `arXiv:2604.09613`)
7. `learning_guide/paper_explanation_guide.md:17-19` (`Chen2026PoolRouting (arXiv:2604.09613)`)
8. `literature/literature_registry.csv:70` (`REF070`, `2604.09613`)
9. `viva/research_defence_handbook.md:30`, `viva/viva_presentation.md:64`, `viva/viva_question_bank.md:61,480` (`Chen2026PoolRouting` resolving to `2604.09613`)

**CI Blind Spot:** `validation/verify_all_deliverables.py:207` enforces `quarantined_dois = ["10.1287/mnsc.2022.4357", "10.1016/j.jmva.2003.08.002", "1902.07573"]` and omits `2604.09613`.

### 3.2 *The Best of Many Worlds* Reference Defect (`arXiv:2011.10124`)
- Canonical preprint for Balseiro, Lu, & Mirrokni (2023, *Operations Research* 71(1):101–119, `DOI: 10.1287/opre.2021.2242`), *"The Best of Many Worlds: Dual Mirror Descent for Online Allocation Problems"*, is **`arXiv:2011.10124`** (whereas `arXiv:2002.10421` is the earlier ICML 2020 paper *"Dual Mirror Descent for Online Allocation Problems"*).
- **Defects on Disk:**
  1. `paper/references.bib:249-259` & `paper/references_clean_pool.bib:249-259` (`balseiro2022best`): omit `eprint = {2011.10124}` and `archivePrefix = {arXiv}`.
  2. `paper/research_paper.md:495` (`[24]`) & `thesis/mtech_thesis.md:1356` (`[51]`): omit `arXiv:2011.10124`.
  3. `omega_inf_v4/reports/scientific_novelty_matrix_v4.md:31`: misattributes **`arXiv:2002.10421`** to *"The Best of Many Worlds: Dual Mirror Descent for Online Allocation Problems"*.

---

## 4. Exact Disclosure Template for Supervisor Sign-Off (Institutional Compliance)

> **NOTE:** Do NOT modify `thesis/`, `paper/`, `synopsis/`, or `README.md` without explicit candidate + supervisor authorization. The template below is prepared inside `PROJECT_OMEGA_INFINITY/01_RESEARCH_INTELLIGENCE/` for institutional review and supervisor sign-off.

```markdown
## AI-Assistance, Multi-Agent Execution, and Authorship Disclosure

1. **Institutional Authorship & Responsibility**
   - **Candidate:** [Full Name, Roll/Registration No.]
   - **Supervisor(s):** [Supervisor Name(s), Department, Institution]
   - **Thesis Title:** Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength
   - The candidate and supervisor take full academic responsibility for the scientific framing, verification of claims, boundary qualifications, and final written thesis/manuscript submitted for evaluation.

2. **Explicit Disclosure of Multi-Agent Automated Execution**
   - Across experimental lineages `main`, `rescue_v3`, `path_b`, `omega_inf_v2`, `omega_inf_v3`, `omega_inf_v4`, and audit/remediation environment `PROJECT_OMEGA_INFINITY`, multi-agent AI workflows executed automated software engineering, simulation/replay harnesses, statistical re-aggregation, unit/regression testing, and draft technical report generation under human-in-the-loop oversight.
   - Specifically, the multi-agent swarms generated and executed the Python simulation scripts, CSV outputs, and internal verification ledgers; these artifacts were NOT independently hand-coded line-by-line by the candidate prior to audit, and are disclosed transparently rather than represented as unassisted manual coding.

3. **Human Direction, Independent Verification & Writing Boundary**
   - Human candidate/supervisor actions required prior to final submission:
     - [ ] Checked and confirmed compliance with institutional / university AI-use policy for M.Tech dissertations.
     - [ ] Audited all experimental claims, negative results (including `EWMA-PM` TOST equivalence, `BiCaR-Shared` non-significance, `E_Q_Proxy` leakage retraction, and `OfflineLP` / guard repairs), and boundary limitations (`BiCaR_scientific_audit.md`).
     - [ ] Executed or directly verified the clean-room reproduction suite (`pytest` + reproduction harness) on a pinned environment from candidate-controlled workspace.
     - [ ] Authored/revised all final thesis, synopsis, and paper prose directly (with AI restricted strictly to automated consistency/citation/lint checking).
     - [ ] Completed oral defence readiness on the simplified final pipeline, equations, counterexamples, and negative-result boundaries.

4. **Supervisor & Candidate Sign-Off**
   - **Candidate Signature & Date:** _________________________  Date: __________
   - **Supervisor Signature & Date:** ________________________  Date: __________
```
