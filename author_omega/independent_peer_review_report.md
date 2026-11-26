# Independent Hostile Academic Peer Review & Scientific Integrity Report

**Project:** Online Cost Calibration for Budget-Constrained Multi-LLM Routing (`BiCaR`)  
**Workspace:** `omega_absolute/author_omega/`  
**Date:** 2026-11-26  
**Deliverable ID:** Author ∞ Deliverable #11 (Division E — Agents 28–30, Independent Critic `C1`)  
**Audited Draft:** `author_omega/research_paper_v1.{md,tex}` vs. raw CSVs, JSONs, source code, 58-entry `paper/references.bib`, and visual inspection of all 8 PNG figures.

---

## 1. Overall Verdict on Draft `v1`

- **Top-Tier Conference Verdict (NeurIPS / ICML / ICLR / KDD / TMLR):** **`REJECT`** (`Major Revision` for journal/M.Tech committee).
- **Substantive Assessment:** The core scientific contribution—Theorem 1's heterogeneous KKT impossibility, the honest falsification of coupled `BiCaR-Hier` by `EWMA-PM` on tariff shocks, the closed-form Gauss–Seidel fixed-point spillover formula, the 2-way ANOVA regime map, and the four negative operational boundaries—is **Accept-grade in substance**. However, `v1` contained **8 CRITICAL, 9 MAJOR, 6 MODERATE, and 4 MINOR** technical, numerical, bibliographic, mathematical, and visual defects that must all be resolved to earn **`Accept`** on `v2`.

---

## 2. Complete Finding Ledger & Resolution Map (`v1 -> v2`)

### CRITICAL Findings (8/8 — All Targeted for Complete Fix in `v2`)
| ID | Defect Found by Independent Critic `C1` | Verified Ground Truth | Exact Resolution Applied in `v2` |
|---|---|---|---|
| **CRIT-01** | `25,385 routing streams` sums `24,025` method-runs with `1,360` unique streams (apples-to-oranges unit error). | `24,025` multi-split/prospective method-runs (`3,395` streams) + `16,760` post-pilot method-runs (`1,360` streams) = **`40,785` method-runs across `4,755` unique streams** (+ `3,540` diagnostic sensitivity runs). | Standardize unit-consistent counts (`40,785` method-runs across `4,755` unique streams) everywhere. |
| **CRIT-02** | Gauss–Seidel example claimed $\nu_1=0.25$ reached $+0.212$ nats (impossible above its $0.1744$-nat asymptote) AND claimed `3.07x` at $k=1$. | `compute_toy_gauss_seidel_trace` alternates 2 arms ($\nu_1 = 0.50$, ceiling $+0.349$ nats; $k=30$ hits $+0.212$ nats $= +23.6\%$); exact $k=1$ ratio is **`3.74x`** (`0.07316/0.01958`; uncoupled `3.71x`), $k=10$ is `3.20x`, half-life is `3.40x`. | State $\nu_1=0.50$ alternating two-arm trace (and note $\nu_1=0.25$ steady-state $+0.174$ nats $= +19.1\%$); fix `3.07x` $\to$ `3.74x` (`3.2x–3.7x`). |
| **CRIT-03** | Claimed `Static-λ` trails `PD-Base` on `10/10` domains (`p = 0.0020`). | `Static-λ` edges `PD-Base` slightly on `MuSR` (`+0.07 pp`) and `Chinese-Eval` (`+0.45 pp`); true win count is **`8/10` domains, exact clustered Wilcoxon `p = 0.0098`**. | Update to `8/10` domains, `p = 0.0098`, noting why $\rho < 1$ avoids exhaustion on `MuSR` and `Chinese-Eval`. |
| **CRIT-04** | Attributed `BiCaR-Hier`'s `+1.86 pp` MBPP matched-spend Pareto gap to `BiCaR-Shared` and cited Fig. 6a (`SPROUT 5x gpt-4o-mini`) for MBPP. | On `RB_MBPP_mixed`, `BiCaR-Shared` is **`+1.722 pp`** (**`+1.64 pp`** over `EWMA-PM` `+0.079 pp`) and `BiCaR-Hier` is `+1.936 pp` (`+1.86 pp` over `EWMA-PM`); Fig. 6a plots `SPROUT 5x gpt-4o-mini` (`EWMA-PM +1.243 pp` > `Hier +1.173 pp` > `Shared +0.146 pp`). | Report exact `BiCaR-Shared +1.64 pp` and `BiCaR-Hier +1.86 pp` on MBPP, cite Fig. 6a strictly for `SPROUT 5x gpt-4o-mini`, and remove SPROUT+RB holdout `+0.41 pp` from RouterBench-only Table 5 row. |
| **CRIT-05** | Stated SPROUT multi-provider price-cut loss as `-0.16 to -0.71 pp`. | `Receipt-Scalar` is **`-0.0825 pp`** (`-0.08 pp`), so all passive calibrators span **`-0.08 to -0.71 pp`** vs. `Oracle-Cost PD +0.996 pp`. | Update to `-0.08 to -0.71 pp` and `+0.996 pp`. |
| **CRIT-06** | `v1.md` References `[1]–[58]` had `21/58` stale preprints/truncated authors including missing co-author **`Long Chen`** on `[46] Lai2026EquiRouter`; `v1.tex` `\bibliography{references}` failed inside `author_omega/`. | Upgraded `paper/references.bib` has full verified authors, 18 peer-reviewed venues, years, volumes, and pages. | Programmatically regenerate all 58 `.md` references from `paper/references.bib` and maintain synced `references.bib` in both `author_omega/` and `paper/`. |
| **CRIT-07** | Conflated exploratory uncorrected $p$-values (`n=9` shocks `p=0.012`, Virgin-7 `p=0.0469`, OLS cells `p=0.0425`) with confirmatory Holm–Bonferroni inference. | `n=9` shock test is exploratory uncorrected (`H2H` family `p_Holm = 0.375` at `n=5`, `1.00` at `n=4`, `1.00` at `n=8` FB mixed); Virgin-7 `p_Holm = 0.5156`; global-42 pooling `p_Holm = 0.328`. | Explicitly label every exploratory/uncorrected $p$-value alongside its exact family `p_Holm` and disclose global-42 pooling (`Diag 7`). |
| **CRIT-08** | Observation 1 wrote unscaled $\tilde{h}(\alpha\lambda; b) = h(\lambda; b)$ (false without $b/\alpha$); Theorem 1(2) called $\mathcal{L}$ "empirical multiplier distribution" (random, correlated with history). | True dual identity is $\tilde{h}(\alpha\lambda; b/\alpha) = h(\lambda; b)$; Theorem 1(2) Fubini step requires expected budget feasibility and deterministic average marginal law $\bar{\mathcal{L}} = \frac{1}{T}\sum_t \mathrm{Law}(\lambda_t)$. | Patch both Observation 1 and Theorem 1(2) + Appendix A proof rigorously. |

### MAJOR Findings (9/9 — All Targeted for Complete Fix in `v2`)
- **MAJ-01:** Fixed Table 3 control values (`0.975/0.981`, `0.979/0.980`, `0.87–1.00`, **`-69.9% MAE`**) and clarified single-split retrospective (Table 3) vs. multi-split/prospective (Table 4).
- **MAJ-02:** Fixed FusionBench completeness statement to **all 20/20 LLMs** with complete score, cost, and token logs.
- **MAJ-03:** Fixed cross-benchmark ANOVA confounding (`FusionBench Ridge` is already `0.188`; `HistGBR` cuts `-5.7%` to `0.177` while dropping `%Q 39.6% -> 33.3%` and raising `%E -> 62.4%`).
- **MAJ-04:** Fixed state memory (`511 float64 scalars`, $\approx 4.1\,\text{KB}$ RAM at $M=14$) and FLOPs (`~2,200` dense / `< 1,300` symmetric Cholesky).
- **MAJ-05:** Stated exact clean-room reproduction scope (`8/8` SHA-256, `13/13` pytest, `68,416` numeric entries of v3 verification + prior `6,945` Rescue and `560` Main slice checks, all $\max|\Delta|=0.0$).
- **MAJ-06:** Added slice-uniform assumption in Prop. 2, explicit Lemma 1 statement + Prop. 1 & 3 proof sketches in App. A, standalone Corollary 4.1, non-empty mask guard + full Step 7 updates in Algorithm 1, unified 1-based indexing ($t=1,\dots,T$, $n_{\mathrm{rem},t}=T-t+1$), defined $c_{\max}^{\mathrm{opt}}$ and $Q(\lambda_t)$, removed orphaned `BiCaR-PerModel` and `MLP`.
- **MAJ-07:** Regenerated clean, notation-synchronized paper figures in `paper/figures/` (`fig_fb_lodo_clean.png` adding `BiCaR-Shared` bars; `fig_root_cause_clean.png` fixing legend overlap, `100%` y-cap, and $\nu_1=0.50$; `fig_regime_tails_clean.png` replacing `Max B/b` $\to$ `Max Spend/B` and purging `S1/S2B/S3A/FB` codes) and synchronized every figure caption 1:1.
- **MAJ-08:** Explicitly separated AutoBench primary stream tails (`1.686x`, `1.023x` oracle) from leak-free 50/15/35 validation-split tails (`1.39x–1.66x`, `1.026x–1.032x` oracle), plus `Diag 5` `train_p99_guard` mitigation (`1.532x -> 1.033x` Ridge; `1.686x -> 1.132x` HistGBR).
- **MAJ-09:** Locked 100% 1:1 `.md` and `.tex` synchronization across Appendix B title, Table 3/4/A1 precision (`pp` units included), Table A1 LaTeX counter (`\renewcommand{\thetable}{A\arabic{table}}`), and prose wording.

### MODERATE (6/6) & MINOR (4/4) Findings
- Fixed `11.5x` $\to$ **`11.4x`** (`11.4× to 11.8×`), purged all 4 cliché hits (`Crucially`, `decisively`/`decisive`, `catastrophic`), split the 174-word Limitations paragraph and all long sentences, added steady-state mean-field assumptions on Eqs. (8)–(9) and exact `86.3` / `459` half-life phrasing, credited `ParetoBandit`'s geometric forgetting and Chen et al.'s pool vs. cumulative horizon distinction, refined Fig. 4b caption, expanded all undefined acronyms (`pp`, `MAE`, `OLS`, `CoT`, `SLA`, `b_frac`, `p_min`, `k-NN`, `EFRA`, `GF-RLS`), and cited every LaTeX equation/table label in prose.
