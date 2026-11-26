# Manuscript Correction History (`Pre-Author` $\to$ `v1` $\to$ `v2` / Final)

**Project:** Online Cost Calibration for Budget-Constrained Multi-LLM Routing (`BiCaR`)  
**Workspace:** `omega_absolute/author_omega/`  
**Date:** 2026-11-26  
**Deliverable ID:** Author ∞ Deliverable #13 (Editorial & Scientific Revision Trail)

This log records every substantive scientific, statistical, mathematical, bibliographic, structural, and linguistic change applied between the archived pre-Author manuscript (`author_omega/archive_pre_author/research_paper.{md,tex}`), Draft `v1` (`author_omega/research_paper_v1.{md,tex}`), and the finalized, synchronized publication manuscript (`paper/research_paper.{md,tex}` + `paper/BiCaR_Research_Paper.pdf`).

---

## 1. Stage-by-Stage Quantitative Forensics Trajectory

| Metric (`prose_forensics.py` + Bijection + PDF Audit) | Pre-Author (`.tex` / `.md`) | Draft `v1` (`research_paper_v1.{md,tex}`) | Final `v2` (`paper/research_paper.{md,tex}`) | Improvement |
|---|---|---|---|---|
| Mean prose sentence length (words) | `39.0` / `32.55` | `18.39` | **`16.36`** | `-58.1%` vs. pre-`.tex` |
| Sentences > 35 words (%) | `45.8%` / `34.0%` | `9.7%` | **`4.6%`** | `-41.2 pp` (under `<5%` target) |
| Max sentence length (words) | `166` / `125` | `159` *(Limitations wall)* | **`58`** | `-65.1%` |
| Flesch–Kincaid Grade Level | `18.8` | `13.9` | **`12.9`** | `-5.9` grades |
| Gunning Fog Index | `22.0` | `17.0` | **`15.9`** | `-6.1` points |
| Flesch Reading Ease | `18.5` | `28.4` | **`31.7`** | `+13.2` points |
| Passive voice sentences (%) | `11.3%` | `3.8%` | **`2.4%`** | `-8.9 pp` |
| AI cliché hits (`.md` / `.tex`) | `10` (`.tex`) | `4` | **`0` / `0`** | **100% eliminated** |
| Internal lab-code / script leaks | `44+` | `0` | **`0`** | **100% eliminated** |
| `FB` ambiguity (`Fallback %` vs `FusionBench`) | Collided in same cell | `0` | **`0`** | **100% eliminated** |
| `.tex` / `.bib` citation bijection | `58` keys (18 arXiv preprints, 12 truncated lists, 1 missing author) | `58/58` (`0` missing, `0` uncited) | **`58/58`** (34/58 upgraded, `0` fabricated, `0` missing, `0` uncited, `0` broken `\ref`) | **100% verified** |

---

## 2. Phase 1 Changes: `Pre-Author` $\to$ Draft `v1` (Evidence-Based Structural Rewrite)

Driven by Deliverables #5–#10 (Academic Writing Investigation, 12-Rule Evidence-Based Style Guide, Essential Terminology Glossary, 58-Entry Citation Verification, Mathematical Verification, and Clean-Room v3 Reproduction):

1. **Architecture & Narrative Reconstruction:** Replaced the compressed, lab-log-heavy pre-Author manuscript (`19 KB` `.md` diverged from `93 KB` `.tex`) with a fully synchronized, 1:1 section-and-table-matched `.md` and `.tex` manuscript following the 4-move scientific narrative arc (Problem $\to$ Geometric Theory $\to$ Minimal Method + Mechanism $\to$ Blind Validation + Failure Boundaries).
2. **Elimination of 44+ Internal Lab Leaks:** Removed all workspace filenames (`rescue_suite3_fusionbench_lodo.csv`, `rescue_v3`, `run_v3_diagnostics_and_stats.py`), internal phase labels (`Suite 1–5`, `Phase A/B`), and unexpanded abbreviations (`FB` for both Fallback and FusionBench).
3. **Complete Bibliography Repair (34/58 Patched, 0 Fabricated):**
   - Fixed critical missing 2nd author `Long Chen` on `Lai2026EquiRouter` (`Guannan Lai and Long Chen and Han-Jia Ye`).
   - Upgraded 18 arXiv preprints to verified peer-reviewed conference/journal proceedings (`ICLR`, `ICML`, `NeurIPS`, `TMLR`, `AAAI`, `Findings ACL`, `Findings EMNLP`).
   - Expanded all 12 truncated `and others` author lists and populated missing volume/number/page metadata.
   - Synced identical 58-entry `.bib` across `author_omega/` and `paper/`, plus matching 58 numbered Markdown references.
4. **Notation Disambiguation (7 Collisions Fixed):** Standardized `Fallback (%)` vs. `FusionBench`, $c_m(x)$ vs. $\hat{c}_m(x)$ vs. $\tilde{c}_m(x)$, $\gamma_s$ vs. $\gamma_m$, $\mu_s$ vs. $\mu_m$, and $b_{\mathrm{frac}}$ vs. dollar budget $B$.
5. **Clean, Notation-Synchronized Figures:** Regenerated Figures 5, 7, and 8 (`fig_fb_lodo_clean.png`, `fig_root_cause_clean.png`, `fig_regime_tails_clean.png`) removing internal lab titles, fixing legend-curve overlaps, aligning 0–100% y-axis formatting, and synchronizing exact numbers.

---

## 3. Phase 2 Changes: Draft `v1` $\to$ Final `v2` (Hostile Peer Review `C1` + Cognitive Audit `C2` + `Diag 1–7`)

Every finding from Independent Hostile Peer Reviewer `C1` (8 CRITICAL, 9 MAJOR, 6 MODERATE, 4 MINOR in Deliverable #11), Independent Cognitive & Viva Auditor `C2` (53 sentence splits, 30+ definitions, 10 viva Q&As in Deliverable #12), and `Diag 1–7` diagnostics was resolved simultaneously across BOTH `.md` and `.tex`:

### 3.1 Critical & Major Scientific Corrections (`C1`)
- **CRIT-01 (Unit-Consistent Evaluation Scale):** Replaced inconsistent "25,385 streams" phrasing with exact dual-unit reporting: **`40,785` paired method-runs across `4,755` unique routing streams** (`24,025` multi-split/prospective method-runs across `3,395` streams + `16,760` post-pilot retrospective method-runs across `1,360` streams; plus `3,540` diagnostic sensitivity method-runs).
- **CRIT-02 (Exact Gauss–Seidel Step-1 Speedup & Transient vs. Steady State):** Replaced approximate `3.07x` ($k=1$) with exact closed-form **`3.74x`** (`0.073` vs. `0.020` nats; uncoupled `3.71x`), retaining `3.20x` at $k=10$ and `3.40x` half-life (`13.5` vs. `45.9` visits). Explicitly reconciled Eq. (9) steady-state leakage ($+0.174$ nats $= +19.1\%$ at $\nu_1=0.25$) with the alternating 2-arm trace ($\nu_1=0.50$: $+0.349$ nats ceiling, $+0.212$ nats $= +23.6\%$ at $k=30$) and updated `fig_root_cause_clean.png` accordingly.
- **CRIT-03 (`Static-λ` vs. `PD-Base` Domain Wins):** Corrected from `10/10` (`p = 0.0020`, which is `Oracle-Cost PD` vs. `PD-Base`) to exact **`8/10` domains (`exact clustered Wilcoxon p = 0.0098`)**, noting `MuSR` ($+0.07\,\text{pp}$) and `Chinese-Eval` ($+0.45\,\text{pp}$) where `Static-λ` edges `PD-Base`.
- **CRIT-04 (MBPP Matched-Spend Pareto vs. Fig. 6a Attribution):** Reported both `BiCaR-Shared` (`+1.722 pp`, `+1.64 pp` over `EWMA-PM` `+0.079 pp`) and `BiCaR-Hier` (`+1.936 pp`, `+1.86 pp` over `EWMA-PM`) cleanly on `RB_MBPP_mixed`, and attributed Fig. 6a strictly to `SPROUT 5x gpt-4o-mini` (`EWMA-PM +1.243 pp > Hier +1.173 pp > Shared +0.146 pp`).
- **CRIT-05 (S2A Multi-Provider Price-Cut Range):** Corrected `-0.16 to -0.71 pp` to exact **`-0.08 to -0.71 pp`** (`Receipt-Scalar -0.08 pp`, `Receipt-IO`/`RunningAvg -0.16` to `-0.17 pp`, `EWMA -0.33 pp`, `Hier -0.38 pp`, `Shared -0.71 pp` vs. `Oracle-Cost PD +0.996 pp`).
- **CRIT-06/07/08 & MAJ-01–09:**
  - Added `BiCaR-Shared` bars directly onto `fig_fb_lodo_clean.png` (matching all 3 calibrators discussed in text).
  - Updated Table 3 uniform-control `Spend/B` (`Pure-ID` `0.975/0.981` & `0.979/0.980`, `0->5-shot` `0.873–1.001` & `-69.9%` MAE).
  - Standardized Algorithm 1 and Section 3 to unified 1-indexing ($t = 1, \dots, T$, $n_{\mathrm{rem},t} = T - t + 1$) and removed dead variables.
  - Corrected memory and compute footprint to exact **`511 float64` scalars (`~4.1 KB` RAM at $M=14$)** and **`~2,200` dense FLOPs (`<1,300` symmetric Cholesky)**; reported exact CPU speedups **`11.4x`** (`Hier`), **`11.7x`** (`Shared`), **`11.8x`** (`EWMA-PM`) vs. `HistGBR`.
  - Marked the pooled $n=9$ shock test explicitly as **exploratory pooled** in Abstract, Introduction, and Results, and disclosed the Wilcoxon discrete floor $p_{\min} = 2^{-(n-1)}$.
  - Added explicit **Lemma 1** label, **quality-error regret decomposition**, and **concise proof sketches for Propositions 1 and 3** in Appendix A, plus **Table A1** (40k Monte Carlo Verification) and **Table B1** (Budget Overrun Tails).

### 3.2 Integration of `Diag 1–7` Independent Diagnostics
- **Diag 1 (Closed-Loop Cross-Model Bleed):** Added live SPROUT $5\times$ bleed metric (`0.7931` for `BiCaR-Hier` vs. `0.2005` for `EWMA-PM`) with explicit metric formula in Section 6.3.
- **Diag 2 (Absolute `Ridge` vs. `HistGBR` Pareto Dominance):** Added exact absolute LODO accuracies proving `Ridge + BiCaR-Shared/EWMA-PM` achieves **`0.6455/0.6462` vs. `HistGBR` `0.6244/0.6254`** (`+2.10` to `+2.18 pp` higher on blind FusionBench) and **`0.7303/0.7311` vs. `0.7208/0.7212`** (`+0.95` to `+0.99 pp` higher on SPROUT+RB) at `11.7x–11.8x` lower CPU latency.
- **Diag 3 (Unconfounded All-Arms MAE):** Added selection-bias-free all-arms MAE confirming `BiCaR-Shared` achieves lowest cost MAE across all four domain families (`-0.019` to `-0.049` nats below `EWMA-PM` on SPROUT+RB; `-0.008` to `-0.015` nats on FusionBench).
- **Diag 5 (Train-Only 99th-Percentile Budget Guard):** Added `train_p99_guard` reducing AutoBench `max Spend/B` from `1.1003x` to `1.0247x` and violation rate from `45.3%` to `1.3%` while gaining `+0.02 pp` mean accuracy.
- **Diag 6 (Long-Horizon Unregularized RLS + Joseph Form at $T=6{,}000$):** Added Joseph-form collapse (`0.2964` clipped / `0.2622` unclipped) vs. Cholesky-regularized RLS (`0.3835`) and `BiCaR-Hier` (`0.3847`, $\|w\|_2 \le 0.47$, $\lambda_{\min} \ge 30.0$).
- **Diag 7 (Strictly Unseen-5 FusionBench & Global 42-Test Holm Disclosure):** Added `5/5` wins on strictly unseen-by-name domains (`EWMA-PM +0.161 pp`, `BiCaR-Shared +0.244 pp`) and transparent 42-test global Holm family disclosure.

### 3.3 Readability, Terminology, and Viva Hardening (`C2`)
- Applied all **53 sentence splits** (>35 words), breaking the 159-word Limitations wall into a crisp 5-bullet list and converting dense prose tails into **Table 5** (ANOVA), **Table 6** (CPU Latency), **Table 7** (Practitioner Deployment Guide), **Table A1**, and **Table B1**.
- Defined **30+ first-use acronyms and domain terms** (`pp`, `MAE`, `b_frac`, `p_min`, `SLA`, `Receipt-Scalar/IO`, `RunningAvg-PM`, `MBPP`, `GPQA`, `vLLM`, `Stackelberg`, `conformal`, `k-NN`, `CoT`, `RHS`, `nats`, `OLS`, `EMA`), removed orphaned tokens (`BiCaR-PerModel`, `MLP`), and disambiguated `\perp\!\!\!\perp` vs. `\perp` and `\varepsilon` vs. `\epsilon_{\mathrm{exp}}`.
- Eliminated the last 4 residual AI clichés (`crucially`, `moreover`, `decisively`, `catastrophic`), reaching **`0` cliché hits** across both `.md` and `.tex`.
- Raised all **10/10 M.Tech Viva Stress-Test questions** from `v1` (`1 CLEAR, 5 PARTIAL, 4 GAP`) to **`10/10 CLEAR`**.
