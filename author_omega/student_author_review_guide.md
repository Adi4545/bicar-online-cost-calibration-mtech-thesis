# Student Author Review & Viva Ownership Guide

**Project:** Online Cost Calibration for Budget-Constrained Multi-LLM Routing (`BiCaR`)  
**Workspace:** `omega_absolute/author_omega/`  
**Date:** 2026-11-26  
**Deliverable ID:** Author ∞ Deliverable #14 (Division E — Student Protection)

This guide walks the M.Tech candidate through every section of the finalized research paper (`paper/research_paper.md` and `paper/research_paper.tex`) so you can **personally verify, own, explain, and defend every single claim, equation, dataset, and limitation** before submission or viva defense.

---

## 1. The One-Minute Elevator Pitch (Memorize This First)

> *"Production LLM gateways route prompts across models whose prices differ by $72\times$ to $352\times$ under fixed dollar budgets, without seeing online answer-correctness labels—only the realized dollar bill after each call. We prove geometrically that standard scalar budget pacers suffer from Heterogeneous Cost-Shift Blindness: one global penalty $\lambda_t$ handles uniform inflation cleanly, but provably fails whenever cost errors differ across domains or models. Testing three sub-millisecond receipt-only calibrators across four benchmarks (including strictly blind FusionBench and AutoBench-2026-10) reveals a sharp regime map rather than a universal winner: simpler per-model EWMA beats hierarchical calibration on tariff shocks because alternating updates leak $43.4\%$ of a single model's price hike onto unchanged models, whereas shared contextual linear calibration shines on shared prompt-structure shifts at $11.7\times$ lower latency than gradient-boosted trees."*

---

## 2. Section-by-Section Author Verification Walkthrough

### Title & Abstract
- **What it claims:** Frames the study honestly as a theoretical and empirical regime-boundary study of online receipt-only cost calibration (not an exaggerated claim that hierarchical `BiCaR-Hier` beats everything).
- **Why written this way:** Top venues (*NeurIPS*, *JMLR*, *Operations Research*) reward crisp ~215-word abstracts that state problem, gap, theory, empirical scope, mechanistic surprise, and exact limits in 6 clean sentences.
- **Candidate Check:** [ ] Confirm you can recite the exact 2-regime rule (`EWMA-PM` for tariff drift; `BiCaR-Shared + Ridge` for shared prompt shifts) and all 4 negative boundaries from memory.

### Section 1 — Introduction (`RQ1–RQ4`, Figure 1)
- **Key concepts to review:** `ex-ante` (before LLM call) vs. `ex-post` (after invoice arrives); dual shadow price $\lambda_t$ (dynamic per-dollar penalty); LODO (holding out an entire prompt domain during offline training); why static $\lambda$ fails ($27\%\text{–}41\%$ fallback).
- **Key figure:** Figure 1 (`fig1_architecture_kkt_geometry.png`) contrasting $0.29\times\text{–}12.03\times$ heterogeneous OOD ratios against $4.87\times\text{–}4.94\times$ uniform 5-shot ratios.
- **Likely examiner question:** *"If you don't observe online quality labels $y_t$, how can you improve routing accuracy at all?"*  
  **Your answer:** *"Because routing depends on the quality-to-cost ratio $\hat{q}_m - \lambda \hat{c}_m$. Even when offline quality rankings stay intact, distorted cost estimates $\hat{c}_m$ break the ranking—and exact dollar bills $c_t$ arrive free on every API call."*
- **Candidate Check:** [ ] Verify all four research questions (`RQ1–RQ4`) align with your thesis objectives.

### Section 2 — Related Work & Positioning (Table 1)
- **Key papers you MUST be able to distinguish cleanly in a viva:**
  - **Offline routers:** `FrugalGPT` (Chen et al., TMLR 2024), `RouteLLM` (Ong et al., ICLR 2025), `CARROT` / `SPROUT` (Somerstep et al., 2025), `RouterBench` (Hu et al., 2024), `FusionBench` (Feng et al., TMLR 2026).
  - **Online labeled BwK routers:** `Dual Mirror Descent` (Balseiro, Lu, & Mirrokni, *Operations Research* 2023), `ParetoBandit` (Taberner-Miller, 2026), `ADP-HT` (Qin et al., 2026), `PILOT` (Panda et al., EMNLP Findings 2025).
  - **Closest label-free neighbors:** `Smoothie` (Guha et al., NeurIPS 2024 — unbudgeted weak-supervision consensus) and `Pool Routing` (Chen et al., 2026 — concurrent vLLM EMA token tracking).
  - **Classical estimation prior art (NEVER claim discounted ridge is our invention!):** `D-LinUCB` (Russac, Vernade, & Cappé, NeurIPS 2019), `EFRA` (Salgado et al., 1988), `Leaky RLS` (Horita et al., IEEE TSP 2004), `GF-RLS` (Lai & Bernstein, IEEE TAC 2024), `Hybrid LinUCB` (Li et al., WWW 2010), and `Additive Backfitting` (Buja, Hastie, & Tibshirani, 1989).
- **Candidate Check:** [ ] Review Table 1 and confirm you can explain in 1 sentence how our work differs from `Smoothie`, `ParetoBandit`, and `D-LinUCB`.

### Section 3 — Theoretical Framework (Table 2, Propositions 1–5, Observation 1, Theorem 1)
- **Key intuition to practice out loud (without symbols!):**
  - *Prop. 1 (1D Dual):* One shared budget turns a $T$-query optimization into one "bang-for-the-buck" cutoff $\lambda^*$.
  - *Obs. 1 (Uniform Invariance):* Scaling all costs by $\alpha$ only changes units; scaling $\lambda \to \alpha\lambda$ gives zero regret.
  - *Thm. 1 (KKT Impossibility — Flagship):* One global volume knob $\lambda$ cannot fix $6\times$ underpriced code prompts and $2\times$ overpriced QA prompts simultaneously on interleaved traffic ($L \ll 1/\eta$).
  - *Prop. 2 (Cross-Slice Starvation):* Underpriced OOD calls drive $\lambda_t$ up and starve ID queries; overpriced OOD calls starve themselves.
  - *Prop. 3 (Concave Oscillation):* Diminishing returns penalize feast-or-famine spending, so keep $\eta \le 0.02$.
  - *Prop. 4 (Discounted Ridge vs. RLS Wind-Up):* Silent features make textbook RLS divide by $\gamma < 1$ repeatedly until float64 precision breaks; keeping $+\mu I$ undecayed prevents wind-up forever.
  - *Prop. 5 (Ex-Ante Hard-Cap Impossibility):* Like a taxi meter printed after the ride, no pre-call filter can stop one giant post-call reasoning invoice from exceeding remaining budget.
- **Candidate Check:** [ ] Verify you can explain the symbol choices in Table 2 ($y_t$ quality label vs. $z_t$ log-cost residual; $\mathrm{Spend}/B$ spend ratio; $\kappa_{\mathrm{sh}}, \kappa_m$ shrinkage constants).

### Section 4 — Online Calibration Family (Equations 4–7, Algorithm 1)
- **Key concepts to review:** Why we regress in **log-cost space** ($\delta = \ln(c/\hat{c})$ converts multiplicative shifts to linear regression); exact update equations of `EWMA-PM` (2 scalars/arm), `BiCaR-Shared` (19 shared prompt cues), and `BiCaR-Hier` (shared + 2 per-model features with clipped cross-residuals); why `< 2,000` FLOPs and `3.3 KB` RAM keep overhead sub-millisecond.
- **Candidate Check:** [ ] Trace Algorithm 1 lines 1–19 by hand on a single query so you never freeze if asked to walk through it on a whiteboard.

### Section 5 — Experimental Design & Clustered Inference
- **Key facts to verify:** Four benchmarks (SPROUT, RouterBench 0/5-shot, blind external FusionBench with `0/6,286` prompt overlap and `5/8` LODO domains unseen by name, AutoBench-2026-10); four semantic studies; why domain/model clustering + Holm–Bonferroni correction is mandatory ($\mathrm{DEFF} = 5.0\text{–}15.6$, preventing pseudoreplication).
- **Candidate Check:** [ ] Confirm you can explain `DEFF` and why naive stream-level $p$-values are invalid.

### Section 6 — Empirical Results, Root-Cause Proof & Negative Boundaries (Tables 3–5, Figures 2–8)
- **Core centerpiece to defend proudly (Section 6.3):** Do NOT sound apologetic that `EWMA-PM` beat `BiCaR-Hier`! Explain it confidently as a **first-principles discovery**:
  1. `EWMA-PM` forgets stale history $3.40\times$ faster (`13.5` vs. `45.9` visits) and separates a $5\times$ shock $3.74\times$ faster at $k=1$ ($3.20\times$ at $k=10$).
  2. Alternating Gauss–Seidel updates leak $w_{\mathrm{sh}}^* = \frac{75}{173}\nu_1\Delta \approx 43.4\%\,\nu_1\Delta$ into the shared intercept ($+0.212$ nats $= +23.6\%$ fake cost inflation onto unchanged models!).
  3. Removing the shared intercept in a retrospective ablation recovers 100% of the shock gap yet drops `Chinese-Eval` from `+0.511` to `+0.018 pp`, proving an irreducible bias–variance trade-off.
- **Systems trade-off (Section 6.4):** `Ridge + BiCaR-Shared/EWMA-PM` runs in **`1.68–1.69 ms/query`** end-to-end vs. **`19.84 ms/query`** for `HistGBR` (**$11.7\times\text{–}11.8\times$ faster**).
- **Four negative boundaries (Section 6.5):** (1) Nonlinear `HistGBR` attenuation on blind FusionBench; (2) Passive price-cut blindness without exploration; (3) Negative within-model $\mathrm{corr}(C,Q)$ on `19/20` AutoBench reasoning models ($\bar{r} = -0.2085$); (4) Heavy-tailed single-call overruns ($1.08\times\text{–}1.69\times$).
- **Candidate Check:** [ ] Inspect Figures 1–8 and verify every caption matches your understanding of the plotted curves.

### Section 7 & Appendices A–C (Table 6)
- **Candidate Check:** [ ] Review Table 6 (Deployment Decision Map), Limitations 1–5, Appendix B (`deepseek-r1` `$0.55/$2.19` OLS check & AutoBench 50/15/35 split check), and Appendix C (reproducibility `max |Δ| = 0.0` across 6,945 core + 3,540 sensitivity runs).

---

## 3. Final Pre-Submission Author Sign-Off Checklist

- [ ] I have read the entire finalized paper (`paper/research_paper.md` / `BiCaR_Research_Paper.pdf`) line by line.
- [ ] I understand and can defend every theorem, equation, table, figure, and limitation without relying on notes.
- [ ] I have replaced all `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]` fields with verified personal and departmental details.
- [ ] I have reviewed the AI-assistance disclosure in Section 7 with my thesis supervisor.
