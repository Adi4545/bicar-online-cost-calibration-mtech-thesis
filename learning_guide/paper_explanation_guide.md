# Paper Walkthrough Guide (Section-by-Section, Table-by-Table & Figure-by-Figure)

> **Purpose:** A complete viva-ready walkthrough of the paper ***"Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength"*** (`paper/research_paper.tex` & `paper/research_paper.md`), covering every **Section (`Sec 1`–`8`)**, every key **Table**, and every **Figure (`Fig 1`–`15`)**.
>
> For every unit, memorize: **(a) What Question It Answers**, **(b) Exact Verified Numbers** (clustered Holm–Bonferroni inference only—zero retracted stream-level $p$-values), and **(c) The Toughest Examiner Question + Exact 30-Second Honest Response**.

---

## Part 1: Section-by-Section Paper Walkthrough

### Abstract & Section 1 — Introduction
- **(a) Question Answered:** Why do label-free budget-paced routers fail under heterogeneous cost shifts, why doesn't one heuristic calibrator dominate everything, and what is the true Two-Regime + Predictor-Capacity trade-off?
- **(b) Key Verified Numbers:** Mean per-query API cost spans **`72.0x`** (`RouterBench`, `11` LLMs), **`118.99x`** (`SPROUT-o3mini`, `14` LLMs), and **`352.5x`** (`AutoBench-2026-10`, `20` Oct-2026 frontier LLMs). Total evaluation: **`24,025` prospective & multi-split streams** + **`1,360` retrospective post-pilot runs** across `4` benchmarks (`SPROUT`, `RouterBench`, blind `FusionBench`, contextual `AutoBench-2026-10`), reproduced bit-identically ($\max|\Delta|=0.000\times 10^0$ on `6,945` prospective rows & `400` retrospective rows). Cluster design effects span $\mathrm{DEFF}=5.0\text{--}15.6$, so all claims rest on domain/model clusters.
- **(c) Toughest Examiner Q & 30-Second Response:** *Q: "If your originally proposed `BiCaR-Hier-Clip` didn't beat simpler baselines everywhere, what is the paper's contribution?"* — **Response:** "Our locked protocol included a pre-specified simplification rule: never overclaim complexity when simpler mechanisms win. We prove the exact KKT impossibility theory explaining why scalar pacing fails under heterogeneous shift (**Theorem 1**), prove why coupled Gauss-Seidel `BiCaR-Hier` leaks `43.35% p_1 Delta` and lags `3.07x–3.40x` behind `EWMA-PM`, and deliver an empirically validated deployment map showing exactly when to use `EWMA-PM` (tariff drift), `BiCaR-Shared + Ridge` (prompt-structure shifts at `1.73 ms/q`, `11.5x` faster than `HistGBR`), or stronger nonlinear predictors."

### Section 2 — Related Work & Non-Overclaiming Positioning
- **(a) Question Answered:** How does our paper position honestly alongside offline routers (`RouteLLM`, `CARROT`, `RouterBench`), BwK/dual pacing (`Badanidiyuru 2013`, `Balseiro 2023`, `ParetoBandit`, `ADP-HT`, `WISERouter`), label-free/pool routers (`Smoothie`, `Chen2026PoolRouting`), and adaptive control (`Russac 2019`, `Salgado 1988`, `Horita 2004`, `Lai & Bernstein 2024`)?
- **(b) Key Verified Numbers:** **`58/58`** verified `.tex`/`.bib` bijection (`0` unverified citations; `3` ID collisions quarantined cleanly). Explicitly credits `Smoothie` / `Chen2026PoolRouting` for label-free / per-model residual calibration concepts and classical RLS/bandit papers for Discounted-Gram stability (**Proposition 4**).
- **(c) Toughest Examiner Q & 30-Second Response:** *Q: "How does your work differ from `Chen2026PoolRouting` (`arXiv:2604.09613`) and `Smoothie` (`arXiv:2412.04692`)?"* — **Response:** "`Smoothie` selects label-free via latent consensus quality without per-query cost/dollar pacing, while `Chen2026PoolRouting` calibrates per-model output token lengths in homogenous pools. Our contribution characterizes the cross-domain/cross-model billing KKT boundary (**Theorem 1**, **Props 2–3, 5**), documents empirical specialization (`EWMA-PM` vs `BiCaR-Shared`) across `72x–352x` cost-span benchmarks, and measures predictor-capacity attenuation (`Ridge` vs `HistGBR`)."

### Section 3 — Problem Formulation & Ex-Ante Predictors
- **(a) Question Answered:** What is the strict label-free filtration $\mathcal{F}_{t-1}$, how are features and $(\hat{q}_m, \hat{c}_m)$ computed ex-ante, and what is `OPT(b)`?
- **(b) Key Verified Numbers:** Filtration observes only `(x_s, m_s, c_{s, m_s})` (`zero` online $q_t$, `zero` counterfactual costs). `PromptFeaturizer` extracts `10` surface cues + `48` SVD dims fit on `id_train` (`BiCaR` uses first `18`, with `non_ascii_ratio` at col `3`, clipped `[-5, 5]`). Dual pacing `PD-Base`/`Pathwise` ($\eta=0.02$), `EMA` ($\eta=0.05, \beta=0.10$), $\lambda_{\max}=100/b_s$.
- **(c) Toughest Examiner Q & 30-Second Response:** *Q: "Why test both `Ridge` (`1.73 ms/q`) and `HistGBR` (`19.8 ms/q`)?"* — **Response:** "Predictor capacity is a central empirical axis of our study: offline `Ridge` runs `11.5x` faster at inference and leaves structured contextual log-cost error (`79.4%` shared variance on `RouterBench`), which `BiCaR-Shared` fixes in `0.056 ms/q`. Nonlinear `HistGBR` cuts static prompt error before deployment (`FusionBench`), testing how much room remains for online calibration."

### Section 4 — Theoretical Analysis (`1 Theorem + 1 Observation + 5 Propositions`)
- **(a) Question Answered:** What can scalar pacers handle (`Obs. 1`), why do heterogeneous shifts cause irreducible regret (`Thm. 1`), how do ID/OOD starvation (`Prop. 2`) and heavy tails (`Props 3, 5`) act, and why do simple calibrators outperform coupled `BiCaR-Hier` on shocks (`Prop. 4`, `Cor. 4.1`, Gauss-Seidel fixed point)?
- **(b) Key Verified Numbers (`40,000`-query MC proof, `hijacking_theory.py`):** **Obs. 1 ($\rho \equiv 3$):** regret `0.000000`, $\tilde{\lambda}/\lambda^* = 3.000000$. **Thm. 1:** gap `-2.07 pp` even knowing $Q_{\text{true}}$. **Prop. 2:** $\lambda$ inflates `+35.4%`, starving ID `-4.67 pp`; calibration recovers `+6.15 pp`. **Cor. 4.1:** Unregularized RLS eigenvalue hits **`5,790.89`** after 1,000 steps ($0.25\cdot 0.99^{-1000}$, 15-digit match) and loses float64 SPD at $T=5{,}000\text{–}6{,}000$ on real RouterBench (`-2.45` to `-13.78 pp`), vs Bounded-Gram `max_||w|| = 0.4385`. **Gauss-Seidel Leakage:** $w_{\mathrm{sh}}^* = \frac{75}{173} p_1 \Delta \approx 0.4335\, p_1 \Delta$, plus `3.07x–3.40x` slower warm-start shock response than `EWMA-PM`.
- **(c) Toughest Examiner Q & 30-Second Response:** *Q: "Does Proposition 4's norm bound hold in coupled `BiCaR-Hier`?"* — **Response:** "Conditioning $\lambda_{\min}(A_t + \mu I) \ge \mu$ holds unconditionally. For weights, standalone `BiCaR-Shared`/`BiCaR-PM` satisfy the bound directly (`|y_t| <= B_y`), while coupled `BiCaR-Hier` originally lacked clipping on cross-residuals `y_t - w^\top \psi`; adding 1-line cross-residual clipping (`BiCaR-Hier-Clip`) closes the soundness proof at `< 0.01 pp` empirical difference across `3,255` paired runs."

### Sections 5 & 6 — Retrospective, Prospective (`24,025` Streams) & Forensic Audits
- **(a) Question Answered:** How do `EWMA-PM`, `BiCaR-Shared`, and `BiCaR-Hier-Clip` perform across domain shifts, price shocks, predictor backbones, and clean-room audits?
- **(b) Key Verified Numbers (Clustered Holm Inference, `Table 11–12`):**
  - **Log-Cost MAE:** `BiCaR-Hier-Clip` vs uncalibrated raw beats `10/10` S1 Ridge ($p_{\text{Holm}}=0.0156$), `9/10` S1 HistGBR ($p_{\text{Holm}}=0.0234$), `8/8` blind `FusionBench` Ridge ($p_{\text{Holm}}=0.0312$), `7/8` `FusionBench` HistGBR ($p_{\text{Holm}}=0.0469$); vs `EWMA-PM` on blind `FusionBench`: `6/8` Ridge ($p_{\text{Holm}}=0.1094$ NS) & `5/8` HistGBR ($p_{\text{Holm}}=0.1094$ NS).
  - **Tariff Shocks (`EWMA-PM` wins):** `EWMA-PM` beats `BiCaR-Hier-Clip` on `5/5` S2B shock models (`-0.193 pp`, `n=15` cells `p=0.0125`), `3/4` `FusionBench` S3B shocks (`-0.034 pp`; `-0.042 pp` under leak-free OLS `$0.55/$2.19` correction), and `8/9` pooled exploratory shock models (`-0.123 pp`, `p=0.0117`; `0/8` excl. `deepseek-r1`, `p=0.0078`).
  - **Contextual Prompt Shifts + Linear `Ridge` (`BiCaR-Shared` wins):** `9/10` retro S1–S2 pooled (`10/10` mixed, $p=0.0020$), `8/8` blind `FusionBench Ridge` pooled ($+0.223\text{ pp}$, $p_{\text{Holm}}=0.0469$), `8/8` `FB Ridge` mixed ($+0.299\text{ pp}$, $p_{\text{Holm}}=0.0469$), `8/10` Tier-B Holdouts (`+0.323 pp`, `6/7` Virgin-7 `+0.414 pp`), and **`+1.86 pp` matched-spend Pareto over `EWMA-PM` on `MBPP`**.
  - **Predictor-Capacity & Negative Boundaries:** Blind `FusionBench HistGBR` collapses ALL calibrators & `TrueC-PD` (`+0.195 pp`, $p=0.25$) to null ($p_{\text{Holm}}=1.0000$); `S2A` price cuts hurt all passive calibrators (`-0.16` to `-0.71 pp`); `AutoBench-2026-10` shows `19/20` models with negative `corr(C,Q)` (`mean -0.2085`); budget tails reach `1.084x` (`S2A`), `1.106x` (`S2B`), `1.686x` (`AutoBench` single `$0.523 = 79.4% B` call, `1.023x` even `TrueC-PD`).
- **(c) Toughest Examiner Q & 30-Second Response:** *Q: "Your `FusionBench deepseek-r1` had a `0.302x` cost difference and `AutoBench` Suite 4A had an in-sample `lambda_0` leak—did those invalidate your findings?"* — **Response:** "We audited both Forensically! First, across all `6,286` `FusionBench` rows, realized `cost` matches official DeepSeek-R1 rates (`$0.55/$2.19`) to `8.67e-19` USD (stale Together AI column `$3/$7`); leak-free train-only OLS correction widens `EWMA-PM`'s lead (`-0.034 -> -0.042 pp`). Second, re-running contextual `AutoBench` under a strict disjoint 50/15/35 split reproduces identical null calibrator deltas and `1.39x–1.66x` tails."

---

## Part 2: Quick Guide to Key Tables & Figures (`Tables 11–12`, `Figs 1–14`)

- **Table 1 / 2 (Retro LODO):** Explains schedule split (`MBPP mixed_uniform` `+1.27/+2.39 pp`, `+3.38/+5.34 pp` ID vs contiguous bursts negative due to temporal $\lambda$ segregation + Second Best OOD quality bias) and symmetric `Chinese-Eval` OOD recovery (`+2.07 pp` OOD).
- **Table 11 (`results/tables/table11_master_holm_multilevel.md`):** Master Multi-Level Clustered Holm-Bonferroni ledger across blind `FusionBench`, `S1–S4`, `Tier B`, and `Family M` MAE (`24,025` prospective & multi-split streams).
- **Table 12 (`results/tables/table12_budget_overrun_tails.md`):** Budget overrun tails (`1.084x–1.686x`) & anti-confounded spend correlations validating Proposition 5.
- **Figures 1–8:** Retrospective mechanisms: cost spreads vs `0->5-shot` (Fig 1), trajectories (Fig 2), LODO bars (Fig 3), 3-benchmark shocks (Fig 4), Obs 1 controls (Fig 5), falsified `OSPR`/`Hull` & norm inflation (Fig 6), Prop 3 $\eta$ collapse & 10-domain MAE-vs-Accuracy slope (Fig 7), backbones & M1 latency (Fig 8).
- **Figures 9–14:** Prospective validation: S2A/S2B `EWMA-PM` wins (Fig 9), blind `FusionBench` LODO & shocks (Fig 10), multi-split `HistGBR` attenuation & `T=5,000–6,000` RLS SPD collapse (Fig 11), `MBPP` matched-spend Pareto (`+1.86 pp`) & `1.73` vs `19.8 ms/q` latency (Fig 12), Gauss–Seidel leakage (`75/173 p1 Delta`, `3.07x–3.40x` speed) & 2-way ANOVA (`79.4%` vs `33.3%` `%Q`) (Fig 13), and Two-Regime Deployment Map & budget tails (Fig 14).
*(Note: Additional Table 13 & Figure 15 from the post-hoc diagnostic suite are integrated directly alongside these once finalized.)*

---

## Rapid-Fire Viva Cheat-Sheet (10 Must-Know Numbers)

| # | Metric | Exact Verified Value |
| :---: | :--- | :--- |
| **1** | Benchmark cost spreads | `72.0x` (RB), `118.99x` (SPROUT), `352.5x` (AutoBench-2026-10) |
| **2** | Upstream SPROUT duplicates purged | `276` (`53` tr∩va, `51` tr∩te, `10` va∩te); `0/6,286` `FusionBench` overlap |
| **3** | Uniform `0->5-shot` ratio (Obs. 1) | `4.87x–4.94x` (`1.43%` spread across 11 LLMs; `26,802` aligned pairs) |
| **4** | RLS SPD Collapse (`T=5,000–6,000`) | `-2.45` to `-5.84 pp` (`-13.78 pp` unclipped) vs Discounted-Gram `||w|| <= 0.47` |
| **5** | Gauss–Seidel shock bottleneck | `3.07x–3.40x` slower than `EWMA-PM`; `w_sh^* = (75/173) p_1 Delta` (`~0.4335 p_1 Delta`) |
| **6** | `EWMA-PM` wins tariff drift | Beats `Hier-Clip` on `5/5` S2B (`-0.193 pp`), `8/9` pooled shocks (`p=0.0117`) |
| **7** | `BiCaR-Shared` wins linear LODO | `8/8` blind `FB Ridge` pooled (`p_Holm=0.0469`), `1.73 ms/q` (`11.5x` < `HistGBR`), `+1.86 pp` `MBPP` Pareto |
| **8** | Log-cost MAE reduction vs raw | Holm-significant on all 4 families (`p_Holm = 0.0156–0.0469`; NS vs `EWMA-PM` `0.1094`) |
| **9** | Four negative boundaries | `FB HistGBR` null (`p_Holm=1.0`); `S2A` cuts `-0.16 to -0.71`; `AutoBench corr(C,Q)<0` (`19/20`); `1.686x` tail |
| **10** | Clean-room repro parity | `max|Delta| = 0.000e+00` (`6,945` prospective rows & `400` retrospective rows) |
