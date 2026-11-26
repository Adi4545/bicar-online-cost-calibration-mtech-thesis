# Independent Novelty Destruction & Honest Empirical Reframing Report

**Date:** `2026-11-26`  
**Reframed Position:** **Option 2 — Honest Comparative Theoretical & Empirical Regime-Boundary Study** (*Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength*).  
**Supersedes:** Pre-rescue claim of universal `BiCaR-Hier-Clip` algorithmic dominance and uncredited novelty on Bounded-Gram RLS (`Theorem 3`).

---

## 1. Stage E Screening & Stage F Pilot Falsifications (Preserved Intact)

- **Stage E (8 Finalists):** `F1` (Huber BT), `F3` (style-correctness), `F6` (TSAD ranking), and `F7` (drift conformal forecasting) were destroyed outright against 2024–2026 prior art; `F5` and `F8` were rejected at Stage G; `F4` (Weighted kNN Shapley) was falsified in Stage F Pilot 2 against *Weighted kNN Banzhaf* (`arXiv:2605.21033`).
- **Stage F Pilot 1 Falsifications inside `F2`:**
  1. **`OSPR` (Flat-Prior OOD Quality Shrinkage) FAILED on 6/9 LODO domains** (`MBPP -11.0%`, `GPQA -3.8%`, `RAGBench -2.3%`, `Enterprise-NLP -1.3%`, `MMLU-Pro -0.7%`, `MATH -0.6%`) because frozen quality predictors retain cross-domain rank ordering even when $R^2_{\text{OOD}} < 0$.
  2. **`UCH` (Global Upper-Convex-Hull Pruning) FAILED** (`-18.9%` on `MBPP`).

---

## 2. Second-Round Hostile Opposition: Falsification of Universal `BiCaR-Hier-Clip` Dominance

Prospective multi-split and benchmark-wide testing across **`24,025` rescue evaluation runs** (`SPROUT`, `RouterBench`, `FusionBench` `arXiv:2507.10540`, `AutoBench-2026-10`) falsified the naive story that hierarchical calibration (`BiCaR-Hier-Clip`) is the universal winner:

1. **Simple Per-Model `EWMA-PM` Beats `BiCaR-Hier-Clip` on API Price Shocks:** Across `n=9` unique shocked target models (`5` in SPROUT S2B + `4` in FusionBench S3B), `BiCaR-Hier-Clip - EWMA-PM = -0.123 pp` (`1/9` wins, exact Wilcoxon `p = 0.0117`; `0/8` excluding `deepseek-r1`, `p = 0.0078`). Closed-form Gauss-Seidel intercept leakage ($w_{\text{sh}}^* \approx \frac{75}{173} p_1 \Delta$), `3.07x–3.40x` slower per-model response (`half-life 45.86 vs 13.51`), and wall-clock vs. event-time decay asymmetry cause `BiCaR-Hier-Clip` to lag and bleed cost inflation onto unshocked models.
2. **Literal vs. Substantive Simplification Trigger:** The scripted trigger evaluated to `fired: false` literally solely due to `S1 HGB mixed` (`+0.0886 pp`, `p = 0.7695`), which flips negative (`-0.0203 pp`) when excluding the dev-engineered `Chinese-Eval` domain, while `statistically_fired: true` and `verdict: "SUBSTANTIVELY_FIRED_ON_ACCURACY"`.
3. **BiCaR-Shared Leads Linear-Backbone LODO, While HistGBR Collapses Blind LODO Headroom to Null:** On `S1 Ridge Pooled`, `BiCaR-Shared` leads (`+0.225 pp`, `7/10`, `p = 0.0273`); on blind `FusionBench HistGBR`, nonlinear capacity absorbs static cost curvature so all calibrators (and oracle `TrueC-PD`, `p = 0.25`) collapse to statistical null (`p_Holm = 1.0000`), except `FB:mbpp` where per-model opposite-sign shifts favor `EWMA-PM`.
4. **Heavy-Tail & Price-Cut Boundaries:** No passive zero-exploration calibrator discovers asymmetric price cuts (`-0.16` to `-0.71 pp` vs `TrueC-PD +0.995 pp` on `S2A`), and post-call reasoning token variance breaks deterministic hard cumulative caps (`1.1056x` on `S2B o3-mini`; `1.6860x` on `AutoBench Gpt-5.6-sol`, `Proposition 5`).

---

## 3. Honest Novelty Separation (Explicit Credits vs. Genuine Contributions)

### Explicitly Inherited & Disclaimed (Zero Novelty Claimed)
- **Bandit Pacing & Online BwK:** `Badanidiyuru et al. (2013)`, `Agrawal & Devanur (2016)`, `Balseiro et al. (2023)`, `ParetoBandit (2026)`, `ADP-HT (2026)`, `PILOT (2025)`, `WISERouter (2026)`, `BaRP (2025)`.
- **Label-Free Consensus & Token EMA:** `Smoothie (2024)` (label-free consensus routing), `Chen et al. (2026, arXiv:2604.09613)` (label-free online EMA byte/token calibration). We NEVER claim "first label-free budgeted router".
- **Regularized / Discounted Ridge & Gauss-Seidel Decomposition:** `BiCaR-Shared` is algebraically equivalent to D-LinUCB (`Russac et al., 2019`) and Leaky RLS (`Horita et al., 2004`); `Bounded-Gram` spectral bounds (`Proposition 4`, demoted from former `"Theorem 3"`) synthesize `Salgado et al. (1988)`, `Horita et al. (2004)`, `Russac et al. (2019)`, and `Lai & Bernstein (2024)`; `BiCaR-Hier` adapts `Hybrid LinUCB` (`Li et al., 2010`) and additive backfitting (`Buja et al., 1989`).

### Genuinely Novel & Scientifically Defensible Contributions (Survives Hostile 2026 Peer Review)
1. **Formal KKT Theory of Heterogeneous Cost-Shift Blindness (`Theorem 1`, `Observation 1`, `Proposition 2`, `Proposition 3`):** First tight domain-specific characterization separating scalar-invariant uniform scaling (`RouterBench 0->5-shot`, `4.87x–4.94x`) from active-boundary heterogeneous $\rho_m(x) = c_m(x)/\hat{c}_m(x)$ impossibility in 100% label-free online budgeted routing, including the exact temporal burst-length mixing condition $L \ll 1/\eta$ and symmetric ID/OOD starvation externality.
2. **Mechanistic Two-Regime & Predictor-Capacity Decomposition:** Explains from first principles (2-way residual ANOVA `%Q/%M/%E`, closed-form Gauss-Seidel intercept leakage, and BLAS/IEEE float64 `non_ascii_ratio` dormancy breakdown vs. `Joseph-Unreg-RLS` & `Chol-Reg-RLS`) when `EWMA-PM` (tariff shocks), `BiCaR-Shared` (linear-backbone shared prompt shifts at `1.73 ms/q` CPU), or offline nonlinear `HistGBR` (`19.8 ms/q`) succeeds or saturates.
3. **Disciplined Negative Boundaries & Statistical Protocol Correction:** Exposes stream-level pseudoreplication (`DEFF = 5.0–17.4` under shared underlying test pools) with domain/model-clustered Holm inference (`FB_Unseen5` separately reported), heavy-tail cap impossibility (`Proposition 5`), and price-cut exploration blindness.
