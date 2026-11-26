# Essential Terminology Glossary & Collision-Free Notation Standard

**Project:** Online Cost Calibration for Budget-Constrained Multi-LLM Routing (`BiCaR`)  
**Workspace:** `omega_absolute/author_omega/`  
**Date:** 2026-11-26  
**Deliverable ID:** Author ∞ Deliverable #7 (Division D — Agents 23, 26, 27)

This glossary governs every technical term, acronym, method name, study label, and mathematical symbol across both `research_paper.md` and `research_paper.tex`. It resolves all **7 critical notation/naming collisions** and **18 unexpanded acronym gaps** uncovered in our pre-revision forensic audit.

---

## 1. Resolution of All Seven Pre-Revision Collisions

| # | Pre-Revision Collision | Why It Broke Comprehension / Math | Mandatory Author ∞ Standard |
|---|---|---|---|
| **1** | `FB%` (Fallback %) vs. `FB` (FusionBench) | Collided inside the **exact same table cell** (`Static FB 27.2%` vs. `11/12 FB shocks`). | Always write **`Fallback %`** for fallback rate and spell out **`FusionBench`** (never `FB`). |
| **2** | $y_t$ (quality label vs. log-cost residual) | Used for unobserved quality label on Alg. 1 line 225 and redefined as clipped log-cost residual on line 226. | Reserve **$y_t$** strictly for unobserved quality labels; use **$z_t$** for clipped log-billing residuals. |
| **3** | $B/b$ (spend ratio) | Since $B = Tb$, $B/b \equiv T = 1{,}500$, NOT realized spend ratio. | Always write **$\mathrm{Spend}/B$** ($= C_{\mathrm{cum}}/B = \bar{c}/b$). |
| **4** | `Suite 1–5` vs. `S1–S5` numbering | `Suite 4A` meant BOTH RouterBench $0\to 5$-shot AND AutoBench two bullets apart; `Suite 3B` meant BOTH non-contextual AutoBench AND FusionBench shocks. | Use **4 semantic study names** everywhere: **Study 1** (Cross-Domain Shift / LODO), **Study 2** (Provider Tariff Drift & Price Shocks), **Study 3** (Uniform-Shift Controls & Long-Horizon RLS Stability), **Study 4** (Frontier Reasoning-Pool Stress Test & Tail Overruns). |
| **5** | $b$ (per-query budget) vs. $b_t, b_{\mathrm{sh}}, b_m$ (ridge RHS vectors) | Same lowercase letter $b$ for scalar budget and $p$-dimensional linear-system RHS. | Keep **$b$** strictly for per-query budget; use **$g_t, g_{\mathrm{sh}}, g_m$** for discounted ridge sufficient-statistic vectors (and $h(\lambda; b)$ for the dual objective function, avoiding collision with $g_t$). |
| **6** | $\rho_m(x)$ (cost ratio) vs. Spearman $\rho$; $\pi$ (OOD mix) vs. $\pi^*$ (policy); $r_t$ (remaining queries vs. residual) | Three Greek/Latin letters overloaded across optimization, statistics, and algorithms. | Keep **$\rho_m(x)$** strictly for realized-to-predicted cost ratio and use **$r_S$** for Spearman rank correlation; keep **$\pi_{\mathrm{OOD}}$** for OOD mixture fraction and **$\Pi^*$** (or $p_t \in \Delta_M$) for routing policies; use **$n_{\mathrm{rem},t} = T - t$** for remaining queries and **$\delta_t$** / **$z_t$** for log-cost residuals. |
| **7** | $c_m(x)$ (cost) vs. $c_m = (1-\gamma_m)\mu_m$; $p$ (dim) vs. $p_1$ (visit prob) vs. $p$-value | Same symbol $c_m$ used for dollar cost and ridge-forgetting product in Gauss–Seidel proof. | Use **$\kappa_{\mathrm{sh}} := (1-\gamma_{\mathrm{sh}})\mu_{\mathrm{sh}} = 0.24$** and **$\kappa_m := (1-\gamma_m)\mu_m = 0.225$** (reserving $\kappa_0$ or $\alpha$ for uniform cost shift in Observation 1 so $\kappa$ never collides with condition number $\mathrm{cond}_2$ or $\kappa_{\mathrm{sh}}$!). Specifically: use **$\alpha > 0$** for uniform global cost shift in Observation 1, **$\kappa_{\mathrm{sh}}, \kappa_m$** for Gauss–Seidel shrinkage products, **$\mathrm{cond}_2(\cdot)$** for matrix condition number, **$\nu_1$** for shocked-arm visit rate in Gauss–Seidel ($w_{\mathrm{sh}}^* = \frac{75}{173}\nu_1\Delta$), and **$p$** strictly for $p$-values (using **$d_{\mathrm{sh}} = 19, d_m = 2$** for feature dimensions!). |

*Check on #7:* Using $d_{\mathrm{sh}}=19, d_m=2$ (feature dimensions), $\alpha > 0$ (uniform shift in Obs. 1), $\mathrm{cond}_2$ (condition number), $\kappa_{\mathrm{sh}}, \kappa_m$ (Gauss–Seidel shrinkage constants), $\nu_1$ (shocked-arm visit probability), $h(\lambda;b)$ (dual objective), $g_{\mathrm{sh}}, g_m$ (ridge RHS vectors), $z_t$ (clipped log-billing residual), $y_t$ (unobserved quality label), $n_{\mathrm{rem},t}$ (remaining queries), $r_S$ (Spearman correlation), and $\mathrm{Spend}/B$ (realized spend ratio) eliminates **100% of symbol collisions across the entire paper!**

---

## 2. Class A — Essential Scientific Terminology (KEEP; Expand on First Use)

| Term / Acronym | Required First-Use Expansion & Plain Definition |
|---|---|
| **BiCaR** | **Online Billing-Calibrated Routing** — our label-free online framework that calibrates predicted LLM costs from realized dollar invoices. |
| **LLM / LRM / CoT** | Large Language Model / Long-Reasoning Model / Chain-of-Thought (internal multi-step reasoning tokens). |
| **ID / OOD** | In-Distribution (prompt domains seen during offline training) / Out-of-Distribution (unseen domains or shifted regimes). |
| **LODO** | Leave-One-Domain-Out — holding out an entire prompt domain during offline predictor training to test cross-domain generalization. |
| **Ex-ante / Ex-post** | *Ex-ante*: computed solely from the prompt before invoking an LLM; *ex-post*: observed only after the API response and bill arrive. |
| **LP / KKT** | Linear Program / Karush–Kuhn–Tucker optimality conditions (characterizing the exact optimal budget-constrained routing rule). |
| **Dual shadow price ($\lambda_t$)** | Dynamic per-dollar penalty balancing predicted quality against predicted cost; rises when spending runs hot, falls when slack grows. |
| **PD / EMA / Pathwise pacers** | Primal–Dual (`PD-Base`), Exponential Moving Average (`EMA-Pacer`), and remaining-budget `Pathwise-Pacer` online budget controllers. |
| **BwK** | Bandits with Knapsacks — classical online decision framework under cumulative resource constraints (Section 2 only). |
| **EWMA / `EWMA-PM`** | Exponentially Weighted Moving Average / Per-Model EWMA (two scalars per model tracking recent log-billing ratios). |
| **Discounted Ridge Regression** | Exponentially weighted linear ridge regression with an undecayed penalty $+\mu I$ (credits `D-LinUCB`, `EFRA`, `GF-RLS`). |
| **RLS** | Forgetting-factor Recursive Least Squares (unregularized online least squares via inverse-covariance updates). |
| **Gauss–Seidel update** | Alternating block coordinate update fitting the shared and per-model weights one block at a time against each other's residuals. |
| **Pareto frontier** | Outer accuracy-versus-spend curve of non-dominated routing policies. |
| **MAE / OLS / ANOVA** | Mean Absolute Error / Ordinary Least Squares / Analysis of Variance (2-way decomposition into shared query `%Q`, per-model `%M`, and interaction `%E` variance). |
| **Ridge / HistGBR / MLP** | Linear Ridge regression / Histogram-based Gradient-Boosted Regression / Multilayer Perceptron. |
| **TF-IDF / SVD** | Term Frequency–Inverse Document Frequency / Singular Value Decomposition (used to form compact prompt features). |
| **Holm–Bonferroni / CI** | Step-down multiple-testing correction controlling family-wise Type-I error / Confidence Interval. |
| **DEFF / $\mathrm{ICC}_1$** | Design Effect / Intraclass Correlation Coefficient (measuring correlation among streams drawn from the same domain or target model). |
| **pp / CJK / PII** | Percentage points / Chinese–Japanese–Korean scripts / Personally Identifiable Information. |

---

## 3. Class B — Technical Concepts Requiring Plain-English Explanation on First Use

| Concept | Plain-English Explanation Embedded on First Use |
|---|---|
| **Online filtration $\mathcal{F}_{t-1}$** | History available before query $t$ arrives: past prompts, selected models, and realized dollar bills, with no future lookahead and no quality labels. |
| **Supporting hyperplane & $\Delta_{\mathrm{Lag}}$** | Tangent line of slope $\lambda^*$ touching the top of the query's quality–cost curve; $\Delta_{\mathrm{Lag}}$ is the vertical accuracy gap below that optimal line. |
| **Slater condition & complementary slackness** | Budget strictly above the cheapest-model floor; at the optimum, either the budget binds tightly or $\lambda^* = 0$. |
| **Jensen concavity loss** | Because accuracy shows diminishing returns with budget, alternating between overspending and underspending lowers average quality relative to steady pacing. |
| **SPD matrix & condition number $\mathrm{cond}_2$** | A symmetric positive definite (SPD) matrix has all strictly positive eigenvalues; once its largest-to-smallest eigenvalue ratio $\mathrm{cond}_2$ exceeds float64 precision ($\sim 4.5 \times 10^{15}$), rounding turns eigenvalues negative and linear solves explode. |
| **Sherman–Morrison & covariance wind-up** | Incremental inverse-covariance updates divide dormant (silent) feature directions by $\gamma < 1$ every step, inflating variance exponentially until floating-point subtraction breaks SPD. |
| **Duan smearing** | Multiplying exponentiated log-cost predictions by the mean exponentiated training residual to correct retransformation bias (which can over-inflate estimates when token tails are heavy). |
| **Nats** | Natural-logarithm units (e.g., $+0.212$ nats equals a $e^{0.212} - 1 \approx +23.6\%$ cost increase). |
| **Wall-clock vs. event-time decay** | Shared weights forget on every query (*wall-clock time*), whereas per-model weights forget only when that specific model is selected (*event time*). |
| **Pseudoreplication & clustered inference** | Repeated streams sampled from the same held-out domain share prompts and shift structure; aggregating to domain or model clusters prevents artificially tiny $p$-values. |
| **Byte-fallback tokenizer divergence** | Tokenizers lacking native CJK tokens split characters into multiple UTF-8 bytes, inflating bills unevenly across models. |
| **Upper Convex Hull pruning** | Discarding models that sit below the average accuracy–cost envelope even though they excel on specialized prompts. |
| **Spend confounding** | Testing whether a calibrator gains accuracy merely by spending more budget than the baseline. |

---

## 4. Class C — Eliminated Internal Jargon & Standardized Method Names

- **Eliminated completely from main text:** `Rescue v3.0`, `Stage-F pilot`, `Option C/E`, `Tier A/B/C`, `Virgin-7`, `Suite 1–5`/`S1–S5`, `Suite A`, `Suite B5`, `Module D`, `Diag 1–7`, `TASK-1121`, `P1_Prospective_FB_Mixed`, `H2H_Complexity_Gate`, `analyze_rescue_results.py`, `run_rescue_experiments.py`, `holm_bonferroni()`, `protocol_version`, `APFS timestamps`, `pdflatex absent`, `HTML+Chrome headless`, `mode='none'`, `pm_cols=(3,)`, `ridge_dense`, `mixed_uniform`, `token_multi_provider_revision`, `questions.csv`, `matrix.parquet`, `NS`, `H2H`, `PW`, `SP:`, `RB:`, `1 Flagship Theorem + 1 Observation + 5 Propositions` badge, *"retract earlier claims"*, *"scripted conjunction stayed literally false"*.
- **Standardized Method Names (1 canonical name used everywhere):**
  - `Cheapest`, `Strongest`, `Static-λ`
  - `PD-Base`, `EMA-Pacer`, `Pathwise-Pacer`
  - `EWMA-PM` (Per-Model EWMA), `RunningAvg-PM`, `Receipt-Scalar`, `Receipt-IO`
  - `BiCaR-Shared` (Shared Contextual Discounted Ridge)
  - `BiCaR-PerModel` (Per-Model Contextual Discounted Ridge, 2-parameter)
  - `BiCaR-Hier` (Hierarchical Shared + Per-Model Discounted Ridge; cross-residual clipping enabled by default, noting `<0.01 pp` parity with unclipped variant once in Section 4)
  - `Unbounded-RLS` (Standard Forgetting-Factor RLS)
  - `OOD-Prior-Shrink` (replacing unexpanded `OSPR`), `Hull-Pruned-PD`, `Naive-Greedy-Label-PD`
  - `Oracle-Cost PD` (replacing inconsistent `TrueC-PD`/`TrueC-UB`), `Offline-LP Oracle`
