# Heterogeneous Cost-Shift Blindness in Label-Free Online Multi-LLM Routing

**M.Tech Computer Science / Artificial Intelligence Research Repository**  
*KKT Theory, Regime Boundaries, and Empirical Trade-Offs of Online Billing Calibration*  
**Protocol Version:** `1.0_FROZEN + rescue_prospective + rescue_v3_audit`  
**Clean-Room Reproducibility:** Exact byte-for-bit parity (`max|diff| = 0.000e+00`) across `6,945` rescue rows and `4,160` retrospective cells (`8/8` SHA-256 dataset checksums, `13/13` pytest passing).

---

## 1. Research Overview (Option C/E — Complementary Mechanisms & Regime Boundaries)

Production multi-LLM gateways route each prompt across heterogeneous LLM portfolios spanning **$72\times$–$352.5\times$** in per-query API cost (`RouterBench`, `SPROUT-o3mini`, `FusionBench`, `AutoBench-2026-10`) under cumulative dollar budgets. While online correctness labels $y_t$ are rarely observed in production, **every API completion deterministically returns exact token counts and the realized dollar bill $c_t$**.

This repository proves the KKT structural theory of **Heterogeneous Cost-Shift Blindness** (`1 Flagship Theorem + 1 Observation + 5 Propositions`) and maps the exact empirical regime boundaries of 100% label-free receipt-only billing calibrators (`EWMA-PM`, `BiCaR-Shared`, `BiCaR-Hier-Clip`, `Receipt-Scalar`, `Receipt-IO`) across **`24,025` completed rescue streams + `1,360` retrospective streams**:

1. **Observation 1 (Uniform Cost-Shift Scalar Invariance):** Uniform multiplicative scaling ($\rho_m(x) \equiv \kappa$, e.g., `RouterBench 0-shot -> 5-shot` at `4.87x–4.94x` across `26,802` aligned pairs) preserves KKT optimality under $\tilde{\lambda} = \kappa\lambda^*$ with zero asymptotic KKT regret.
2. **Theorem 1 (Flagship — Heterogeneous Cost-Shift KKT Impossibility):** When $\rho_m(x) = c_m(x)/\hat{c}_m(x)$ varies across domains (`0.29x–12.03x`) or models (single-model `3x–5x` price hikes), *every* static or i.i.d.-mixed adaptive scalar pacer ($L \ll 1/\eta = 50$) suffers strictly positive KKT regret, inducing symmetric ID/OOD starvation (**Proposition 2**) and concave oscillation loss (**Proposition 3**).
3. **Proposition 4 (Prior-Art-Credited Discounted-Gram Stability vs. RLS Collapse):** Crediting Russac et al. (2019), Salgado et al. (1988), and Lai & Bernstein (2024), undecayed ridge anchors prevent full-rank `UnbRLS` SPD collapse (`-2.45` to `-13.78 pp` at $T = 5{,}000\text{–}6{,}000$ on real `RouterBench`); cross-residual clipping (`BiCaR-Hier-Clip`) is a zero-cost soundness closure (`< 0.01 pp` empirical gap across `3,255` runs).
4. **Proposition 5 (Ex-Ante Hard-Cap Impossibility):** Because realized invoices $c_t$ are revealed ex-post and heavy-tailed (up to `$0.523 = 79.4% B` in a single `AutoBench` call), ex-ante routing masks act strictly as **soft ex-ante reserve guards** (`max B/b = 1.084x` S2A, `1.106x` S2B, `1.686x` AutoBench, `1.023x` even for oracle `TrueC-PD`); hard caps require provider-side `max_tokens` limits.

## 2. Honest Rescue v3.0 Findings & Deployment Map

Under domain/model-clustered **active Holm-Bonferroni inference** (`results/tables/table11_master_holm_multilevel.md`), our locked simplification trigger **substantively fired on accuracy** (`BiCaR-Hier-Clip` retired as universal winner):
- **Pure Provider Tariff Drift $\implies$ Deploy `EWMA-PM` (`0.045 ms/q`, 2 scalars/arm):** Beats `BiCaR-Hier-Clip` on `5/5` S2B shock models (`-0.193 pp`), `3/4` blind `FusionBench` shock models (`-0.034 pp`; OLS-corrected `-0.042 pp`), and `8/9` exploratory pooled shock models (`exact Wilcoxon p = 0.0117`). We prove analytically why coupled `BiCaR-Hier` loses: `3.07x–3.40x` slower warm-start response, permanent alternating Gauss-Seidel shared-intercept leakage ($w_{\text{sh}}^* = \frac{75}{173} p_1 \Delta \approx 0.4335 p_1 \Delta$), and wall-clock vs. event-time decay asymmetry (`rescue_v3/root_cause_and_mechanism_report.md`).
- **Shared Prompt-Structure Shift with Fast Linear Backbones $\implies$ Deploy `BiCaR-Shared` (`0.056 ms/q`; `1.73 ms/q` end-to-end CPU vs. `19.79 ms/q` `HistGBR` = `11.5x` faster):** Wins `8/8` on blind `FusionBench Ridge` pooled (`+0.223 pp`, $p_{\text{Holm}}=0.0469$) and mixed (`+0.299 pp`, $p_{\text{Holm}}=0.0469$), `+1.86 pp` over `EWMA-PM` on matched-spend `MBPP` Pareto, and `8/10` (`+0.323 pp`) / `6/7` virgin (`+0.414 pp`) on clean zero-overlap holdouts.
- **Universal Log-Cost MAE Reduction (Holm-Significant Across All 4 Families):** `10/10` S1 Ridge ($p_{\text{Holm}}=0.0156$), `9/10` S1 HistGBR ($0.0234$), `8/8` blind FusionBench Ridge ($0.0312$), `7/8` HistGBR ($0.0469$).
- **Four Sharp Negative Boundaries:** (1) `HistGBR` collapses blind `FusionBench` LODO accuracy gains (and oracle `TrueC-PD`) to null ($p_{\text{Holm}}=1.0000$); (2) passive zero-exploration calibrators miss simultaneous price cuts (`S2A`: `-0.16` to `-0.71 pp` vs. `TrueC-PD +0.995 pp`); (3) `AutoBench-2026-10` exhibits negative within-model $\mathrm{corr}(C,Q)$ on `19/20` reasoning models (`mean r = -0.2085`); (4) single-call reasoning outliers breach soft reserve guards (`1.08x–1.69x`).

## 3. Repository Map & Quick Reproduction

- `paper/`: `research_paper.tex`, `research_paper.md`, `references.bib` (`46/46` exact bijection), `BiCaR_Research_Paper.pdf`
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
