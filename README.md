# Online Cost Calibration for Budget-Constrained Multi-LLM Routing

**M.Tech Computer Science / Artificial Intelligence Research Repository**  
*A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength*  
**Protocol Version:** `1.0_FROZEN + rescue_prospective + rescue_v3_audit + omega_inf`  
**Reproducibility (corrected 2026-12-09):** Results are re-runs by the author of the same pipeline, not independent replications. In the pinned environment (`PROJECT_OMEGA_INFINITY/06_INDEPENDENT_VERIFICATION/requirements_pinned.txt`, Python 3.11) re-runs match committed result tables exactly; in newer library versions learned-predictor results drift by up to a few tenths of a pp. Dataset checksums: `4/8` match the committed registry byte-for-byte; the other `4/8` (SPROUT, RouterBench 0/5-shot, FusionBench) match on row counts and content but not SHA-256, because rebuilt Parquet files are re-serialised. See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) and [`CHANGES_2026-12-09.md`](CHANGES_2026-12-09.md).

---

> **Post-review corrections (2026-12-09).** These corrections take precedence over the text below. Full details are in `thesis/mtech_thesis.md` §7.8, `CHANGES_2026-12-09.md` and `REPRODUCIBILITY.md`.
> - **`+1.64 pp` (BiCaR-Shared vs EWMA-PM) is one held-out-domain cell** (RouterBench Ridge, MBPP). Across all 4 matched-spend Pareto scenarios the mean is `−0.25 pp` and the median `−0.51 pp` (2/4 positive). Across 20 Suite-1 cells the mean is `+0.23 pp` and the median `+0.19 pp` (16/20 positive).
> - **Stationary "no difference" is inconclusive.** X4v2 EWMA-PM − None, n = 14 domains: held-out `+0.063 pp`, TOST p = `0.101` (±0.25) / `0.056` (±0.30); in-distribution `−0.070 pp`, TOST p = `0.260` / `0.206`. Equivalence is not shown.
> - **The held-out tariff-shift `+2.13 pp` is driven by `kandk`** (`+33.4 pp`). The median is `−0.11 pp`, and the mean without `kandk` is `−0.28 pp`. The in-distribution shift gain is robust (median `+0.84 pp`, 14/14 positive).
> - **Same-pipeline re-runs, not independent or blind.** Pinned-environment re-runs match the committed results exactly, while newer library versions drift. 4/8 dataset files are byte-identical on re-acquisition; the other 4/8 match on rows and content only. FusionBench and AutoBench were acquired later through the same pipeline, so they are not blind.
> - **The X5v2 "hard stop" is a hindsight-admission diagnostic** (it saw the bill before admitting a call). The deployable ex-ante cap (`src/routing/ex_ante_cap.py`, best variant max + EWMA) puts 0% (stationary) and 8.9% (5× hike) of traces over budget at bf = 0.30, with max spend/B of 1.031 (1.094 worst over all tested budgets). No tested ex-ante rule guarantees ≤ B.
> - **Offline LP oracle:** its quality matches the exact LP (900/900 feasible). Its printed B/b (1.000 / 0.822) was not measured; the measured minimum-cost optimal spend is 0.599 / 0.509.
> - **Citation:** arXiv:2604.08075 (Dual-Pool Token-Budget Routing) replaces an earlier arXiv listing that was withdrawn as its duplicate.


## 1. Research Overview (Option 2 — Honest Empirical Reframing & Regime Boundaries)

Production multi-LLM gateways route each prompt across heterogeneous LLM portfolios spanning **$72\times$–$352.5\times$** in per-query API cost (`RouterBench`, `SPROUT-o3mini`, `FusionBench`, `AutoBench-2026-10`) under cumulative dollar budgets. While online correctness labels $y_t$ are rarely observed in production, **every API completion deterministically returns exact token counts and the realized dollar bill $c_t$**.

This repository proves the KKT structural theory of **Heterogeneous Cost-Shift Blindness** (`1 Flagship Theorem + 1 Observation + 5 Propositions + Corollary 4.1`) and maps the exact empirical regime boundaries of 100% label-free receipt-only billing calibrators (`EWMA-PM`, `BiCaR-Shared`, `BiCaR-Hier-Clip`, `Receipt-Scalar`, `Receipt-IO`) across **`24,025` prospective method-runs (`3,395` unique streams) + `16,760` retrospective method-runs (`1,360` unique streams) = `40,785` total runs across `4,755` streams**:

1. **Observation 1 (Uniform Cost-Shift Scalar Invariance):** Uniform multiplicative scaling ($\rho_m(x) \equiv \kappa$, e.g., `RouterBench 0-shot -> 5-shot` at `4.87x–4.94x` across `26,802` aligned pairs) preserves KKT optimality under $\tilde{\lambda} = \kappa\lambda^*$ with zero asymptotic KKT regret.
2. **Theorem 1 (Flagship — Heterogeneous Cost-Shift KKT Impossibility):** When $\rho_m(x) = c_m(x)/\hat{c}_m(x)$ varies across domains (`0.29x–12.03x`) or models (single-model `3x–5x` price hikes), *every* static or i.i.d.-mixed adaptive scalar pacer ($L \ll 1/\eta = 50$) suffers strictly positive KKT regret, inducing symmetric ID/OOD starvation (**Proposition 2**) and concave oscillation loss (**Proposition 3**).
3. **Proposition 4 (Prior-Art-Credited Discounted-Gram Stability vs. RLS Collapse):** Crediting Russac et al. (2019), Salgado et al. (1988), and Lai & Bernstein (2024), undecayed ridge anchors prevent full-rank `UnbRLS` SPD collapse (`-2.45` to `-13.78 pp` at $T = 5{,}000\text{–}6{,}000$ on real `RouterBench`); cross-residual clipping (`BiCaR-Hier-Clip`) is a zero-cost soundness closure (`< 0.01 pp` empirical gap across `3,255` runs).
4. **Proposition 5 (Ex-Ante Hard-Cap Impossibility):** Because realized invoices $c_t$ are revealed ex-post and heavy-tailed (up to `$0.523 = 79.4% B` in a single `AutoBench` call), ex-ante routing masks act strictly as **soft ex-ante reserve guards** (`max B/b = 1.084x` S2A, `1.106x` S2B, `1.686x` AutoBench, `1.023x` even for oracle `TrueC-PD`); hard caps require provider-side `max_tokens` limits.

## 2. Honest Rescue v3.0 Findings & Deployment Map

Under domain/model-clustered **active Holm-Bonferroni inference** (`results/tables/table11_master_holm_multilevel.md`), our locked simplification trigger **substantively fired on accuracy** (`BiCaR-Hier-Clip` retired as universal winner):
- **Pure Provider Tariff Drift $\implies$ Deploy `EWMA-PM` (`0.045 ms/q` calibrator; `1.68 ms/q` E2E Ridge, 2 scalars/arm):** Beats `BiCaR-Hier-Clip` on `5/5` S2B shock models (`-0.193 pp`), `3/4` later-acquired `FusionBench` (not blind) shock models (`-0.034 pp`; OLS-corrected `-0.042 pp`), and `8/9` exploratory pooled shock models (`exact Wilcoxon p = 0.0117`). We prove analytically why coupled `BiCaR-Hier` loses: `3.74x` slower at $k=1$ (`3.20x` at $k=10$, `3.40x` half-life), permanent alternating Gauss-Seidel shared-intercept leakage ($w_{\text{sh}}^* = \frac{75}{173} p_1 \Delta \approx 0.4335 p_1 \Delta$), and wall-clock vs. event-time decay asymmetry (`rescue_v3/root_cause_and_mechanism_report.md`).
- **Shared Prompt-Structure Shift with Fast Linear Backbones $\implies$ Deploy `BiCaR-Shared` (`0.063 ms/q`; `1.69 ms/q` end-to-end Ridge CPU; `11.5x–11.8x` faster than `HistGBR` at `19.84 ms/q`):** Wins `8/8` on later-acquired `FusionBench Ridge` pooled (`+0.223 pp`, $p_{\text{Holm}}=0.0469$) and mixed (`+0.299 pp`, $p_{\text{Holm}}=0.0469$), `+1.64 pp` [single held-out-domain cell: RouterBench Ridge, MBPP; across all 4 matched-spend Pareto scenarios `BiCaR-Shared − EWMA-PM` is mean `−0.25 pp` / median `−0.51 pp` (2/4 positive); across 20 Suite-1 dataset×backbone×domain cells mean `+0.23 pp` / median `+0.19 pp` (16/20 positive)] (`+1.637 pp`; `BiCaR-Hier-Clip` `+1.86 pp` / `+1.857 pp`) over `EWMA-PM` on matched-spend `RB_MBPP_mixed` Pareto, and `8/10` (`+0.323 pp`) / `6/7` previously-unused-split (`+0.414 pp`) on clean zero-overlap holdouts.
- **Universal Log-Cost MAE Reduction (Holm-Significant Across All 4 Families):** `10/10` S1 Ridge ($p_{\text{Holm}}=0.0156$), `9/10` S1 HistGBR ($0.0234$), `8/8` later-acquired FusionBench Ridge ($0.0312$), `7/8` HistGBR ($0.0469$).
- **Four Sharp Negative Boundaries:** (1) `HistGBR` collapses later-acquired `FusionBench` (not blind) LODO accuracy gains (and oracle `TrueC-PD`) to null ($p_{\text{Holm}}=1.0000$); (2) passive zero-exploration calibrators miss simultaneous price cuts (`S2A`: `-0.08` to `-0.71 pp`, with `Receipt-Scalar` `-0.082 pp` vs. `TrueC-PD +0.995 pp`); (3) `AutoBench-2026-10` exhibits negative within-model $\mathrm{corr}(C,Q)$ on `19/20` reasoning models (`mean r = -0.2085`); (4) single-call reasoning outliers breach soft reserve guards (`1.08x–1.69x`, reducible exploratorily via `train_p99_guard` to `1.033x` Ridge / `1.132x` HGB).
- **Post-Review Diagnostic Verification (`Diag 1–7`, Logical Table 13 & Fig. 15):** Confirms unconfounded all-arm common-support MAE reduction (`10/10` S1 Ridge `p=0.00195` vs `PD-Base`, `9/10 p=0.00977` vs `EWMA-PM`), complete exact `Static-Lambda` on `HistGBR` (`0.71012` vs `BiCaR-Shared 0.72352` S1; `0.62167` vs `EWMA-PM 0.62787` FB), `T=6,000` single-thread `Joseph-Unreg-RLS` precision loss ($\lambda_{\min}=-354.4$, $\|w\|=7.67\times 10^4$) and `UnbRLS` collapse (`-8.71 / -12.13 pp`, $\lambda_{\min}=-1.076\times 10^5$, vs. multi-thread BLAS `-2.45 to -13.78 pp`, $\lambda_{\min}=-4.58\times 10^5$) compared with `Chol-Reg-RLS` (`0.38347`, $\lambda_{\max}(P_{\text{BG}}) \le 1/\mu_{\text{sh}} = 0.0333$ & $\lambda_{\min}(A_t+\mu_{\text{sh}} I) \ge 30.0$), and strict unseen-5 `FusionBench` `5/5` (`p=0.0625`).

## 3. Repository Map & Quick Reproduction

- `paper/`: `research_paper.tex`, `research_paper.md`, `references.bib` (`58/58` verified entries), `BiCaR_Research_Paper.pdf`
- `thesis/`: `mtech_thesis.md`, `appendices.md`, `reproduction_instructions.md`, `BiCaR_MTech_Thesis.pdf`
- `synopsis/`: `research_synopsis.md`
- `rescue/` & `rescue_v3/`: Full `24,025`-row rescue suite, Holm-repaired analyzer (`rescue/analyze_rescue_results.py`), and Rescue v3.0 forensic/root-cause audit reports + diagnostics (`rescue_v3/run_v3_diagnostics_and_stats.py`)
- `learning_guide/` & `viva/`: Plain-language student guides, `BiCaR_Interactive_Lab.html`, `BiCaR_Master_Study_Guide.pdf`, `viva_presentation.md`, `viva_question_bank.md` (`155` Q&As), `research_defence_handbook.md`
- `validation/`: `mathematical_foundations.md`, `reproduction_report.md`, `final_scientific_audit.md`, `verify_all_deliverables.py`

```bash
# Verify all 8 SHA-256 dataset digests, 13 pytest tests, and all Rescue v3.0 deliverables
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 validation/verify_all_deliverables.py

# Re-run Rescue v3.0 multi-level Holm stats, FusionBench OLS, AutoBench val-split & root-cause figures
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 rescue_v3/run_v3_diagnostics_and_stats.py --out-dir rescue_v3/repro_check
```
