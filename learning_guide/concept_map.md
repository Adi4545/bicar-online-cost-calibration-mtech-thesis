# Online Cost Calibration Concept Map & Complete Glossary (Levels 0 to 6)

> **Post-review corrections (2026-12-09).** These corrections take precedence over the text below. Full details are in `thesis/mtech_thesis.md` §7.8, `CHANGES_2026-12-09.md` and `REPRODUCIBILITY.md`.
> - **`+1.64 pp` (BiCaR-Shared vs EWMA-PM) is one held-out-domain cell** (RouterBench Ridge, MBPP). Across all 4 matched-spend Pareto scenarios the mean is `−0.25 pp` and the median `−0.51 pp` (2/4 positive). Across 20 Suite-1 cells the mean is `+0.23 pp` and the median `+0.19 pp` (16/20 positive).
> - **Stationary "no difference" is inconclusive.** X4v2 EWMA-PM − None, n = 14 domains: held-out `+0.063 pp`, TOST p = `0.101` (±0.25) / `0.056` (±0.30); in-distribution `−0.070 pp`, TOST p = `0.260` / `0.206`. Equivalence is not shown.
> - **The held-out tariff-shift `+2.13 pp` is driven by `kandk`** (`+33.4 pp`). The median is `−0.11 pp`, and the mean without `kandk` is `−0.28 pp`. The in-distribution shift gain is robust (median `+0.84 pp`, 14/14 positive).
> - **Same-pipeline re-runs, not independent or blind.** Pinned-environment re-runs match the committed results exactly, while newer library versions drift. 4/8 dataset files are byte-identical on re-acquisition; the other 4/8 match on rows and content only. FusionBench and AutoBench were acquired later through the same pipeline, so they are not blind.
> - **The X5v2 "hard stop" is a hindsight-admission diagnostic** (it saw the bill before admitting a call). The deployable ex-ante cap (`src/routing/ex_ante_cap.py`, best variant max + EWMA) puts 0% (stationary) and 8.9% (5× hike) of traces over budget at bf = 0.30, with max spend/B of 1.031 (1.094 worst over all tested budgets). No tested ex-ante rule guarantees ≤ B.
> - **Offline LP oracle:** its quality matches the exact LP (900/900 feasible). Its printed B/b (1.000 / 0.822) was not measured; the measured minimum-cost optimal spend is 0.599 / 0.509.
> - **Citation:** arXiv:2604.08075 (Dual-Pool Token-Budget Routing) replaces an earlier arXiv listing that was withdrawn as its duplicate.



> **Purpose:** This guide maps every concept in the M.Tech thesis ***"Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength"*** from absolute Level 0 foundations to Level 6 research rigor, clustered statistical testing, and the empirical Two-Regime + Predictor-Capacity trade-off. Use the Mermaid dependency graph to see *why* each idea builds on the previous one, and use the master glossary to connect intuition, exact notation, source files, and viva traps.

---

## 1. Visual Concept Dependency Graph (Levels 0 -> 6)

Read the diagram from top (**Level 0**) to bottom (**Level 6**). Every arrow `A --> B` means *"you need concept A to understand or derive concept B."*

```mermaid
flowchart TD
    subgraph L0["Level 0: Core ML & LLM Economics Fundamentals"]
        L0_LLM["LLM Portfolio (M models with 72x-352x cost span)"]
        L0_TOK["Tokenization & API Billing (input + output + reasoning tokens)"]
        L0_COST["Realized Dollar Invoice c_t (paid per API call)"]
        L0_REG["Regularized Linear Regression (Ridge: w = (X^T X + mu I)^-1 X^T y)"]
    end

    subgraph L1["Level 1: Ex-Ante Routing & Predictor Strength"]
        L1_EXANTE["Ex-Ante Predictors (Ridge vs HistGBR: q_hat(x), c_hat(x))"]
        L1_PARETO["Quality-Cost Pareto Frontier (Q*(b) upper concave envelope)"]
        L1_BUDGET["Operational Per-Query Budget Target b (soft reserve + cap warning)"]
    end

    subgraph L2["Level 2: Convex Optimization & Clairvoyant Benchmark"]
        L2_LAG["Lagrangian Relaxation (score_m = q_m - lambda * c_m)"]
        L2_LAM["Scalar Shadow Price lambda (marginal quality per dollar)"]
        L2_KKT["KKT Optimality Conditions (Prop. 1: 1D dual & O(1/T) gap)"]
        L2_LP["Offline Fractional LP Oracle OPT(b)"]
    end

    subgraph L3["Level 3: Label-Free Online Pacing"]
        L3_OBS["Label-Free Bandit Observability (see invoice c_t, NEVER label q_t)"]
        L3_PD["Online Primal-Dual Pacer (PD-Base: step lambda via c_t - b)"]
        L3_PACERS["Alternative Scalar Pacers (EMA-Pacer & Pathwise-Pacer)"]
    end

    subgraph L4["Level 4: Cost-Shift Pathology (Obs 1, Thm 1, Props 2-3, 5)"]
        L4_RHO["Billing-Ratio Field rho_m(x) = c_m(x) / c_hat_m(x)"]
        L4_UNIF["Observation 1: Uniform Cost-Shift Scalar Invariance (rho = kappa)"]
        L4_HET["Theorem 1: Heterogeneous Cost-Shift KKT Impossibility"]
        L4_STARVE["Proposition 2: Symmetric Cross-Slice Misallocation (ID & OOD)"]
        L4_JENSEN["Proposition 3: Heavy-Tailed Bang-Bang Jensen Concavity Loss"]
        L4_HARDCAP["Proposition 5: Ex-Ante Hard-Cap Impossibility (Tail Outliers)"]
    end

    subgraph L5["Level 5: Online Calibrators & Regime Specialization (Prop 4)"]
        L5_RLS["Forgetting-Factor RLS Divergence (P_t ~ gamma^-t at T=5000-6000)"]
        L5_BG["Proposition 4: Discounted-Gram Stability (Russac 2019, Salgado 1988, Lai 2024)"]
        L5_EWMA["EWMA-PM: Fast Per-Model Tracker (Wins Tariff Drift, 0.045 ms/q)"]
        L5_SH["BiCaR-Shared: Contextual Linear Tracker (Wins Prompt Shifts w/ Ridge, 1.69 ms/q E2E)"]
        L5_HIER["BiCaR-Hier-Clip: Coupled Hierarchical (Slowed by Gauss-Seidel Leakage 75/173)"]
    end

    subgraph L6["Level 6: Clustered Inference & Regime-Boundary Map"]
        L6_LODO["LODO Cross-Domain & Blind Prospective FusionBench Evaluation"]
        L6_STATS["Clustered Holm-Bonferroni Inference (Domain n=8/10, Model n=5/4/9)"]
        L6_NEG["Negative Boundaries (HistGBR Attenuation, S2A Price Cuts, GPQA/AutoBench CoT, OSPR/Hull)"]
    end

    L0_LLM --> L1_EXANTE
    L0_TOK --> L0_COST
    L0_COST --> L1_BUDGET
    L0_REG --> L1_EXANTE
    L0_REG --> L5_BG

    L1_EXANTE --> L2_LAG
    L1_PARETO --> L2_KKT
    L1_BUDGET --> L2_LAG

    L2_LAG --> L2_LAM
    L2_LAM --> L2_KKT
    L2_KKT --> L2_LP

    L0_COST --> L3_OBS
    L2_LAM --> L3_PD
    L3_OBS --> L3_PD
    L3_PD --> L3_PACERS

    L1_EXANTE --> L4_RHO
    L3_OBS --> L4_RHO
    L4_RHO --> L4_UNIF
    L2_KKT --> L4_UNIF
    L4_RHO --> L4_HET
    L2_KKT --> L4_HET
    L3_PACERS --> L4_HET
    L4_HET --> L4_STARVE
    L1_PARETO --> L4_JENSEN
    L3_PD --> L4_JENSEN
    L0_COST --> L4_HARDCAP

    L5_RLS --> L5_BG
    L5_BG --> L5_SH
    L5_BG --> L5_HIER
    L4_HET --> L5_EWMA
    L4_HET --> L5_SH
    L5_EWMA --> L6_LODO
    L5_SH --> L6_LODO
    L5_HIER --> L6_LODO

    L2_LP --> L6_LODO
    L6_LODO --> L6_STATS
    L4_UNIF --> L6_NEG
    L4_HARDCAP --> L6_NEG
    L5_HIER --> L6_NEG
```

---

## 2. How the Seven Levels Tell One Coherent Research Story

1. **Level 0 -> Level 1 (From APIs to Ex-Ante Routing):** Different LLMs vary in mean cost by **`72.0x`** (`RouterBench 0-shot`), **`118.99x`** (`SPROUT-o3mini`), and **`352.5x`** (`AutoBench-2026-10`). A router must predict each model's expected quality $\hat{q}_m(x)$ and expected cost $\hat{c}_m(x)$ *before* calling any LLM (using fast linear `Ridge` or nonlinear `HistGBR`), subject to an average per-query budget target $b$.
2. **Level 2 -> Level 3 (From Offline LP to Label-Free Online Pacing):** Strong LP duality (**Proposition 1**) reduces hard-budget routing to choosing $\arg\max_m (q_m(x) - \lambda^* c_m(x))$. Online, ground-truth correctness $q_t$ is **unobserved**, so existing routers (`PD-Base`, `EMA`, `Pathwise`) adapt only a 1D scalar shadow price $\lambda_t$ from realized dollar invoices $c_t$.
3. **Level 4 (The Fundamental Blind Spot — 1 Theorem, 1 Observation, Propositions 2, 3, 5):** Scalar pacing works **losslessly** if costs scale *uniformly* by a constant $\kappa$ (**Observation 1**: $\lambda_t \to \kappa\lambda^*$). It **provably fails** whenever the billing ratio $\rho_m(x) = c_m(x)/\hat{c}_m(x)$ varies *heterogeneously* across domains or models (**Theorem 1**, flag-ship theorem): no single scalar $\lambda$ or i.i.d.-stream trajectory $\{\lambda_t\}$ ($L \ll 1/\eta$) can match a 2D KKT multiplier field $\lambda^*\rho_m(x)$. This miscalibration causes symmetric ID/OOD starvation (**Proposition 2**), heavy-tailed bang-bang oscillation loss (**Proposition 3**), and unavoidable single-call budget tail overruns under ex-ante guards alone (**Proposition 5**).
4. **Level 5 (Simple Calibrators vs. Coupled Hierarchy — Proposition 4):** Because the realized invoice $c_t$ *is* observed on every call, online calibrators regress on log-billing residuals $y_t = \ln(c_t/\hat{c}_{m_t}(x_t))$. Discounted forward-Gram ridge regularization (**Proposition 4**, explicitly crediting Russac et al. 2019, Salgado et al. 1988, Horita et al. 2004, Lai & Bernstein 2024; plus **Corollary 4.1** on RLS wind-up) keeps $\lambda_{\min} \ge \mu$ unconditionally—unlike textbook forgetting-factor RLS, which loses floating-point SPD and collapses at $T = 5{,}000\text{–}6{,}000$ (`-2.45` to `-13.78 pp`). Crucially, our prospective experiments prove **coupled `BiCaR-Hier-Clip` does NOT dominate simpler specialists**: alternating Gauss-Seidel updates slow shock response `3.74x` at $k=1$ (`3.20x` at $k=10$, `3.40x` half-life) and leak $w_{\mathrm{sh}}^* = \frac{75}{173}p_1\Delta$ onto unshocked arms.
5. **Level 6 (Clustered Inference & Two-Regime + Predictor-Capacity Trade-Off):** Evaluated strictly at true independent cluster units ($n=8/10$ domains, $n=5/4/9$ shock models with active Holm–Bonferroni correction), the empirical science gives a crystal-clear **deployment map**:
   - **Tariff drift / isolated API price hikes:** Deploy lightweight **`EWMA-PM`** (`0.045 ms/q`; `1.68 ms/q` E2E Ridge), beating `BiCaR-Hier-Clip` on `5/5` S2B models (`-0.193 pp`) and `8/9` pooled shock models ($p = 0.0117$).
   - **Shared prompt-structure shifts + fast linear predictors:** Deploy **`BiCaR-Shared`** (`0.063 ms/q` calibrator; `1.69 ms/q` E2E Ridge vs `19.84 ms/q` `HistGBR + BiCaR-Hier-Clip`, **`11.5x–11.8x` faster**), winning `8/8` later-acquired `FusionBench Ridge` pooled ($p_{\text{Holm}}=0.0469$) and `+1.64 pp` [single held-out-domain cell: RouterBench Ridge, MBPP; across all 4 matched-spend Pareto scenarios `BiCaR-Shared − EWMA-PM` is mean `−0.25 pp` / median `−0.51 pp` (2/4 positive); across 20 Suite-1 dataset×backbone×domain cells mean `+0.23 pp` / median `+0.19 pp` (16/20 positive)] (`+1.637 pp`; `BiCaR-Hier-Clip +1.86 pp` / `+1.857 pp`) matched-spend Pareto over `EWMA-PM` on `RB_MBPP_mixed`.
   - **Honest negative boundaries:** Strong nonlinear `HistGBR` predictors absorb static OOD shift and collapse later-acquired `FusionBench` (not blind) LODO gains to null ($p_{\text{Holm}}=1.0000$); passive zero-exploration calibrators miss simultaneous price cuts (`S2A`: `-0.08` to `-0.71 pp`); latent CoT benchmarks (`GPQA`/`MATH`, `AutoBench-2026-10` where `19/20` models have negative `corr(C,Q)`) resist prompt-based calibration; and `OSPR`/`Hull`/`Naive-Greedy-Label` fail badly.

---

## 3. Master Concept-by-Concept Glossary

Every source path below is relative to `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/`.

### Level 0 & Level 1: Fundamentals and Ex-Ante Routing

| Concept | 1-Sentence Intuition | Formal Symbol | Where It Lives in `src/` / `rescue/` | Common Viva Misconceptions |
| :--- | :--- | :--- | :--- | :--- |
| **Model Portfolio** | Finite pool of candidate LLMs spanning cheap compact models, mid-tier endpoints, and frontier reasoning models. | $\mathcal{M} = \{1, \dots, M\}$, anchor $m_0$ | [`src/data/loaders.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/data/loaders.py) (`RoutingDataset`) | Thinking $M=2$; our benchmarks span `RouterBench` (`11`), `SPROUT` (`14`), `FusionBench` (`20`), and `AutoBench` (`20`). |
| **Realized Billing Cost** | Actual dollar invoice charged after tokenization and response generation ($72\times\text{–}352.5\times$ mean cost span). | $c_{t, m} = c_m(x_t) > 0$; chosen $c_t$ | [`src/data/loaders.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/data/loaders.py) | Assuming cost depends only on prompt length—ignoring output length (`MBPP`), hidden thinking tokens (`o3-mini`, `AutoBench`), and tariff tables. |
| **Ex-Ante Prediction (`Ridge` vs. `HistGBR`)** | Predicting quality and log-cost strictly from prompt text before calling any LLM; linear `Ridge` stack is `11.5x–11.8x` faster (`1.68–1.73 ms/q`), while nonlinear `HistGBR` (`19.84 ms/q`) fits non-linear prompt cues better. | $\hat{q}_m(x) \in [0, 1]$, $\hat{c}_m(x) > 0$ | [`src/models/predictors.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/models/predictors.py) (`ExAnteRoutingPredictors`) | Assuming online calibration still wins under `HistGBR` on later-acquired `FusionBench` (not blind): stronger nonlinear `HistGBR` collapses LODO gains (even oracle `TrueC-PD`) to $p_{\text{Holm}}=1.0000$. |
| **Duan Smearing Estimator** | Nonparametric correction factor multiplying $\exp(\widehat{\log c})$ so log-space regression stays calibrated in level space (though it can over-inflate raw token counts `1.37x–1.89x`). | $\hat{s}_m = \mathrm{clip}(\frac{1}{n}\sum_i e^{\mathrm{clip}(e_{i,m},-3,3)}, 0.5, 3.0)$ | [`src/models/predictors.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/models/predictors.py) (`_smearing`) | Believing $\mathbb{E}[e^Z] = e^{\mathbb{E}[Z]}$, or missing that token-level `Receipt-IO` inherits `1.37x–1.89x` Duan overprediction on S2A (`max B/b = 1.0196`). |
| **Surface Prompt Cues (`non_ascii_ratio`)** | Ten deterministic string features extracted directly from prompt text, with column 3 tracking non-ASCII character density (`~15,000 q/s` CPU). | $\phi_{\text{surf}}(x) \in \mathbb{R}^{10}$, col 3 = `non_ascii_ratio` | [`src/routing/bicar.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/bicar.py) (`extract_fast_prompt_meta`) | Thinking `BiCaR` uses a neural embedder at runtime; end-to-end featurizer + `Ridge` + `BiCaR-Shared` runs in `1.69 ms/q` on CPU. |
| **Pareto Frontier vs. Matched-Spend** | Maximum expected quality $Q^*(b)$ for budget $b$; routers must be compared along matched realized-spend Pareto curves as well as nominal target $b$. | $Q^*(b)$ concave non-decreasing | [`src/routing/policies.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/policies.py) (`solve_offline_lp_oracle`) | Comparing routers whose realized $B/b$ differs without matched-spend Pareto verification (`RB_MBPP_mixed`: `BiCaR-Hier-Clip` beats `EWMA-PM` by `+1.86 pp`, `BiCaR-Shared` by `+1.64 pp` [single held-out-domain cell: RouterBench Ridge, MBPP; across all 4 matched-spend Pareto scenarios `BiCaR-Shared − EWMA-PM` is mean `−0.25 pp` / median `−0.51 pp` (2/4 positive); across 20 Suite-1 dataset×backbone×domain cells mean `+0.23 pp` / median `+0.19 pp` (16/20 positive)]). |

### Level 2 & Level 3: Duality, Oracles, and Label-Free Online Pacing

| Concept | 1-Sentence Intuition | Formal Symbol | Where It Lives in `src/` | Common Viva Misconceptions |
| :--- | :--- | :--- | :--- | :--- |
| **Lagrangian Dual & Prop. 1 (`OPT(b)`)** | Strong duality collapses the $MT$-variable offline LP to a 1D convex dual over $\lambda \ge 0$ with at most $O(1/T)$ integrality gap. | $\mathrm{OPT}(b) = \min_{\lambda \ge 0}[\lambda b + \frac{1}{T}\sum_t \max_m(q_{t,m} - \lambda c_{t,m})]$ | [`src/routing/policies.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/policies.py) (`solve_offline_lp_oracle`) | Thinking a deployable causal router should match `OPT(b)`; `OPT(b)` is clairvoyant over future prompts and true $(q, c)$. |
| **Label-Free Bandit Observability** | Online, the router observes **only** the realized invoice $c_t$ (and token counts) of chosen arm $m_t$—never correctness $q_t$ and never unchosen arms' bills. | $\mathcal{F}_{t-1} = \sigma(\{(x_s, m_s, c_{s, m_s})\}_{s<t})$ | [`src/routing/bicar.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/bicar.py) | Confusing online billing calibration with reward bandits; reward bandits need online human/judge labels $q_t$, whereas zero-exploration billing misses price *cuts* (`S2A`). |
| **Static-$\lambda$ vs. Scalar Pacers (`PD`, `EMA`, `Pathwise`)** | `Static-Lambda` freezes $\lambda_0$ from `id_val` (collapsing up to `77%` fallback under shift); scalar pacers adapt $\lambda_t$ from $c_t - b$ (`PD-Base`, `EMA`, `Pathwise`). | $\lambda_{t+1} = \Pi_{[0,\lambda_{\max}]}(\lambda_t + \frac{\eta}{b_s}\frac{c_t-b}{b_s})$ | [`src/routing/policies.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/policies.py) | Believing `EMA` or `Pathwise` scalar curves solve heterogeneous shift—Theorem 1 proves *every* i.i.d. scalar $\lambda_t$ hits the KKT impossibility wall. |

### Level 4: Theoretical Results (`Observation 1`, `Theorem 1`, `Propositions 2, 3, 5`)

| Concept | 1-Sentence Intuition | Formal Symbol | Reference | Common Viva Misconceptions |
| :--- | :--- | :--- | :--- | :--- |
| **Observation 1 (Uniform Invariance)** | If every model scales identically by $\kappa$, scalar pacing reaches $\tilde{\lambda} = \kappa\lambda^*$ with zero asymptotic KKT regret. | $\rho_m(x) \equiv \kappa \implies \tilde{\lambda} = \kappa\lambda^*$ | [`validation/mathematical_foundations.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/validation/mathematical_foundations.md) | Overclaiming that billing calibration is needed under uniform shift (`RouterBench 0->5-shot` `4.87x–4.94x`, `1.43%` spread): `PD-Base` already matches `TrueC-PD`. |
| **Theorem 1 (Flagship KKT Impossibility)** | Heterogeneous $\rho_m(x)$ across active decision boundaries causes strictly positive KKT regret for all static $\lambda$ and i.i.d. adaptive scalar pacers ($L \ll 1/\eta$). | $\Delta Q_{\text{KKT}} > 0$ for all $\nu$ when $\lambda_t \perp x_t$ | [`src/theory/hijacking_theory.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/theory/hijacking_theory.py) | Applying Theorem 1 blindly to long contiguous bursts ($L \gg 1/\eta = 50$, where $\lambda_t$ tracks regime blocks temporally) instead of interleaved traffic. |
| **Proposition 2 (Symmetric Starvation)** | Under $\rho_{\text{OOD}} > \rho_{\text{ID}}$, $\lambda_{\text{mix}} > \lambda^*$ starves ID (`MBPP`); symmetrically $\rho_{\text{OOD}} < \rho_{\text{ID}}$ starves OOD (`Chinese-Eval`, `RAGBench`). | $\alpha_{\text{OOD}} < \lambda^* < \alpha_{\text{ID}}$ (or reverse) | [`validation/mathematical_foundations.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/validation/mathematical_foundations.md) | Thinking OOD shift only harms OOD accuracy; `MBPP mixed` inflicts `-3.38` to `-5.34 pp` damage on **in-distribution** accuracy. |
| **Proposition 3 (Concave Oscillation Loss)** | Because $Q^*(b)$ is concave, noisy spend oscillations under high $\eta$ or heavy tails destroy quality proportional to $\mathrm{Var}(B_t)$. | $Q^*(\bar{b}) - \mathbb{E}[Q(\lambda_t)] \ge \frac{\mu_Q}{2}\mathrm{Var}(B_t)$ | `Suite B2` & `AutoBench-2026-10` | Using an aggressive step size ($\eta \ge 0.08$) on high-multiplier shifts; keeps operating rule at $\eta \le 0.02$. |
| **Proposition 5 (Ex-Ante Cap Impossibility)** | When realized call cost is observed ex-post and heavy-tailed, no causal router without API `max_tokens` caps can guarantee $B_{\text{spent}} \le B$ a.s. | Single `$0.523 = 79.4% B` call breaks cap (`1.686x`) | `rescue_v3/` & Table 12 | Claiming pathwise reserve guards guarantee zero budget overrun (`S2B` reaches `1.106x`, even oracle `TrueC-PD` reaches `1.023x`). |

### Level 5 & Level 6: Calibrators, RLS Stability (`Prop 4`), and Negative Boundaries

| Concept | 1-Sentence Intuition | Formal Symbol | Where It Lives | Common Viva Misconceptions |
| :--- | :--- | :--- | :--- | :--- |
| **`EWMA-PM`** | Scalar per-model EWMA on log-billing residuals ($\gamma=0.95, \mu=2.0$, half-life `13.5` visits, `0.045 ms/q`). | $w_m = \frac{\sum \gamma^k y_k}{\mu + \sum \gamma^k}$ | `src/routing/baselines.py` | Dismissing `EWMA-PM` as too simple—it beats `BiCaR-Hier-Clip` on `5/5` S2B and `8/9` pooled shock models ($p=0.0117$). |
| **`BiCaR-Shared`** | Contextual 19-D Discounted-Gram ridge shared across models ($\gamma_{\text{sh}}=0.992, \mu_{\text{sh}}=30$, `0.063 ms/q`; `1.69 ms/q` E2E). | $\hat{\delta}_t = \mathrm{clip}(w_{\text{sh}}^\top\psi_t, -2.2, 2.5)$ | [`src/routing/bicar.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/bicar.py) | Deploying `BiCaR-Shared` for single-model price hikes (`+0.03 pp` on `5x gpt-4o-mini`—fails!) instead of shared prompt shifts. |
| **`BiCaR-Hier-Clip` & Gauss-Seidel Leakage** | Coupled shared ($19$-D) + per-model ($2$-D) with residual clipping; alternates slower blocks, causing shared-intercept leakage onto unshocked arms. | $w_{\mathrm{sh}}^* = \frac{75}{173} p_1 \Delta \approx 0.4335\,p_1\Delta$ | [`src/routing/bicar.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/bicar.py) | Defending `BiCaR-Hier-Clip` as a universal winner; per our locked simplification rule, we retire universal claims in favor of the Two-Regime Trade-off. |
| **Prop. 4 & Cor. 4.1 (Discounted-Gram vs. RLS)** | Classical discounted-Gram stabilization keeps $\lambda_{\min} \ge \mu$ unconditionally, whereas textbook RLS loses float64 SPD and collapses at $T=5{,}000\text{–}6{,}000$ (`-2.45` to `-13.78 pp`). | $\lambda_{\min}(A_t + \mu I) \ge \mu$ vs. $\lambda_{\max}(P_t) \sim \gamma^{-t}$ | `rescue/test_rls_failure_regime.py` | Claiming Discounted-Gram itself is novel—we explicitly credit Russac (2019), Salgado (1988), Horita (2004), and Lai & Bernstein (2024). |
| **Honest Negative Boundaries** | Strong `HistGBR` null (`p_Holm=1.0`), `S2A` price-cut blindness (`-0.08` to `-0.71 pp`), `AutoBench` negative `corr(C,Q)` (`19/20`), and failed `OSPR`/`Hull`. | — | Ch. 6 & 7 / `table11–12` | Hiding null/negative experiments; documenting exact limits builds ironclad examiner credibility. |

---

## 4. Viva Mastery Self-Check (7 Questions to Test Yourself)

1. **Level 1–2:** Why do static offline routers (`Static-Lambda`) suffer up to `77%` fallback collapse under OOD shift, and why does Proposition 1 still keep the offline LP integrality gap at $O(1/T)$?
2. **Level 3:** Why can't passive invoice-only routers detect unannounced provider price **cuts** (`S2A`) without exploration?
3. **Level 4:** Why does scalar pacing handle `RouterBench 0->5-shot` (`4.87x–4.94x`) losslessly (Observation 1) yet fail heterogeneously shifted interleaved traffic (Theorem 1)?
4. **Level 4:** Why is a strict a.s. cumulative hard budget cap impossible from ex-ante routing alone when API call costs have heavy tails (Proposition 5)?
5. **Level 5:** Why does `EWMA-PM` beat `BiCaR-Hier-Clip` on `8/9` isolated tariff-shock models (give both speed ratio `3.74x` at $k=1$ / `3.20x–3.40x` and the Gauss-Seidel fixed point $w_{\mathrm{sh}}^* = \frac{75}{173}p_1\Delta$)?
6. **Level 5–6:** When should a practitioner deploy `BiCaR-Shared + Ridge` (`1.69 ms/q` E2E) over `HistGBR + BiCaR-Hier-Clip` (`19.84 ms/q`), and why do accuracy gains over `PD-Base` vanish once `HistGBR` is already paid for on `FusionBench`?
7. **Level 6:** Why did we retract earlier stream-level $p$-values (`n=450, 280`) and switch to domain/model-clustered Holm–Bonferroni tests ($\mathrm{DEFF}=5.0\text{–}15.6$)?
