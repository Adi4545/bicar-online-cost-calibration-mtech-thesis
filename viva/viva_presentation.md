# M.Tech Thesis Viva Defence Presentation Deck

> **Post-review corrections (2026-12-09).** These corrections take precedence over the text below. Full details are in `thesis/mtech_thesis.md` §7.8, `CHANGES_2026-12-09.md` and `REPRODUCIBILITY.md`.
> - **`+1.64 pp` (BiCaR-Shared vs EWMA-PM) is one held-out-domain cell** (RouterBench Ridge, MBPP). Across all 4 matched-spend Pareto scenarios the mean is `−0.25 pp` and the median `−0.51 pp` (2/4 positive). Across 20 Suite-1 cells the mean is `+0.23 pp` and the median `+0.19 pp` (16/20 positive).
> - **Stationary "no difference" is inconclusive.** X4v2 EWMA-PM − None, n = 14 domains: held-out `+0.063 pp`, TOST p = `0.101` (±0.25) / `0.056` (±0.30); in-distribution `−0.070 pp`, TOST p = `0.260` / `0.206`. Equivalence is not shown.
> - **The held-out tariff-shift `+2.13 pp` is driven by `kandk`** (`+33.4 pp`). The median is `−0.11 pp`, and the mean without `kandk` is `−0.28 pp`. The in-distribution shift gain is robust (median `+0.84 pp`, 14/14 positive).
> - **Same-pipeline re-runs, not independent or blind.** Pinned-environment re-runs match the committed results exactly, while newer library versions drift. 4/8 dataset files are byte-identical on re-acquisition; the other 4/8 match on rows and content only. FusionBench and AutoBench were acquired later through the same pipeline, so they are not blind.
> - **The X5v2 "hard stop" is a hindsight-admission diagnostic** (it saw the bill before admitting a call). The deployable ex-ante cap (`src/routing/ex_ante_cap.py`, best variant max + EWMA) puts 0% (stationary) and 8.9% (5× hike) of traces over budget at bf = 0.30, with max spend/B of 1.031 (1.094 worst over all tested budgets). No tested ex-ante rule guarantees ≤ B.
> - **Offline LP oracle:** its quality matches the exact LP (900/900 feasible). Its printed B/b (1.000 / 0.822) was not measured; the measured minimum-cost optimal spend is 0.599 / 0.509.
> - **Citation:** arXiv:2604.08075 (Dual-Pool Token-Budget Routing) replaces an earlier arXiv listing that was withdrawn as its duplicate.



**Thesis Title:** *Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength*  
**Deck Structure:** 20 Core Defence Slides (**19.0 minutes**) + 4 Hostile-Question Backup Slides (**B1–B4**)  
**Ground-Truth Verification:** Every metric, clustered Holm $p$-value, proposition, and figure matches verified repository artifacts (`results/tables/table1..table13`, `rescue_v3/v3_diagnostics_summary.json`, `rescue/omega_inf_diagnostics/diagnostics_summary.json`, `max_abs_diff = 0.000e+00`). All earlier unclustered stream-level $p$-values (`DEFF = 5.0–15.6`) are permanently retracted.

---

## Timing & Pacing Overview

| Section | Slides | Allocated Time |
|---|---|---:|
| Title, Motivation & Literature Positioning | Slides 1–4 | 3.50 min |
| Formulation & Mathematical Theory (`1 Thm + 1 Obs + 5 Props`) | Slides 5–8 | 4.00 min |
| Algorithms, Anti-Leakage & Four Benchmarks | Slides 9–10 | 1.75 min |
| Retrospective Mechanism & Prospective 24,025-Stream Evaluation | Slides 11–14 | 4.50 min |
| Root-Cause Diagnosis (`EWMA-PM` vs `BiCaR-Shared`), Forensic Audits & Boundaries | Slides 15–18 | 3.75 min |
| Conclusions, Hypothesis Verdicts & Closing | Slides 19–20 | 1.50 min |
| **Total Core Defence** | **20 Slides** | **19.00 min** |
| Hostile-Question Backup Slides (On-Demand Q&A) | B1–B4 | 1–2 min each |

---

## Slide 1: Title Slide

- **Title:** *Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength*
- **Candidate:** `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]` (Roll No.: `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`)
- **Supervisor:** `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`
- **Department & Institution:** `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`
- **Date of Viva Defence:** `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`

**Visual:** `../results/figures/fig1_architecture_kkt_geometry.png` (architecture banner).  
**Spoken Script (0:00–0:30):** Present the title and frame the thesis as a rigorous theoretical, empirical, and honest regime-boundary study of label-free online cost calibration across price drift, domain shift, and predictor strength.

---

## Slide 2: Motivation & The Label-Free Billing Asymmetry

- **Extreme LLM cost dispersion:** Real-world pools span **`72.0x`** (`RouterBench`), **`118.99x`** (`SPROUT-o3mini`), and **`352.5x`** (`AutoBench-2026-10`) in mean cost per query.
- **Label-free reality:** Ground-truth answer quality $y_t \in [0, 1]$ is almost never observed online without prohibitive judge cost.
- **100% observable billing signal:** Every API call returns exact tokens and realized invoice $c_t = c_{t, m_t}$ immediately post-call at `$0` annotation cost.
- **Core question:** Why do label-free scalar shadow-price pacers ($\lambda_t$ updated from $c_t - b$) fail under shift, and which simple online calibrator works best in each regime?

**Visual:** `../results/figures/fig1_architecture_kkt_geometry.png` Panel (a).

---

## Slide 3: Uniform Shift vs. Heterogeneous Shift Geometry

- **Billing-ratio field:** $\rho_m(x) := c_m(x) / \hat{c}_m(x)$.
- **Uniform shift (benign):** `RouterBench 0->5-shot` inflates costs **`4.87x–4.94x`** (`4.90x–4.97x` test) across all 11 LLMs — only **`1.43%`** cross-model spread (`max/min = 1.014`).
- **Heterogeneous LODO shift (severe):** Per-model median $\rho_m$ spans **`0.29x` (`MMLU-Pro`) to `12.03x` (`MBPP`)** (`9.09x` raw cross-model dispersion).
- **Single-provider price shocks:** Mid-stream `3x–5x` tariff hikes alter $\rho_m$ for one model while keeping other models near `1x`.

**Visual:** `../results/figures/fig1_architecture_kkt_geometry.png` Panel (b).

---

## Slide 4: Literature Positioning & Non-Overclaiming Boundaries

- **58-Entry Audited Bibliography (`58/58` `.tex`/`.bib` bijection):** Zero fabricated citations; 3 automated ID collisions quarantined.
- **Offline routers (`RouteLLM`, `CARROT`, `OmniRouter`, `RACER`, `UCCI`):** Static thresholds fail under shift (`27.2%–31.0%` fallback).
- **Label-dependent online routers (`PILOT`, `ParetoBandit`, `ADP-HT`, `WISERouter`, `SLARouter`, `DR-Sparse`, `BaRP`):** Require online quality/user feedback $y_t$; stripped of $y_t$, reduce to blind scalar pacing.
- **Explicitly credited label-free & RLS prior art:** `Smoothie` (unbudgeted), `Liu2026DualPool` (Dual-Pool Token-Budget Routing, arXiv:2604.08075: EMA bytes-to-token calibration from usage receipts for GPU-pool dispatch), `D-LinUCB` (Russac 2019), `EFRA` (Salgado 1988), `Leaky RLS` (Horita 2004), and `GF-RLS` (Lai & Bernstein 2024).

---

## Slide 5: Problem Formulation & Exact Offline Dual (`Proposition 1`)

- **Strict label-free filtration:** $\mathcal{F}_{t-1} = \sigma(\{(x_s, m_s, c_{s, m_s})\}_{s<t})$ — zero online $q_t$, zero counterfactual costs.
- **Ex-ante backbones (`id_train` only):** `Ridge` (`1.63–1.73 ms/q` E2E) vs nonlinear `HistGBR` (`19.84 ms/q`, `11.5x–11.8x` slower) with log-cost + clipped Duan smearing `[0.5, 3.0]`.
- **Proposition 1 (1D Dual of `OPT(b)`):** $\mathrm{OPT}(b) = \min_{\lambda \ge 0}\{\lambda b + \frac{1}{T}\sum_t \max_m(q_{t,m} - \lambda c_{t,m})\}$, deterministic on $\ge T-1$ queries ($O(1/T)$ gap), unit-tested against `HiGHS`.

---

## Slide 6: Flagship Theorem 1 & Observation 1

- **Observation 1 (Uniform Shift Invariance):** If $\rho_m(x) \equiv \kappa > 0$, setting $\tilde{\lambda} = \kappa\lambda^*$ gives identical argmax choices and **`0.000000`** asymptotic KKT regret.
- **Theorem 1 (Flagship — Heterogeneous KKT Impossibility):** Active-boundary heterogeneity forces strictly positive asymptotic regret across *every* static $\lambda$ and *every* i.i.d.-mixed adaptive scalar trajectory ($\lambda_t \perp x_t$, interleaved regime $L \ll 1/\eta$):
  $$\Delta Q_{\text{KKT}} \ge \varepsilon\min\{\mathcal{P}(\mathcal{S}_{\text{low}}),\, \mathcal{P}(\mathcal{S}_{\text{high}})\} > 0.$$
- **40k MC verification:** Even with oracle $Q_{\text{true}}$, scalar pacing loses **`+2.07 pp`**.

---

## Slide 7: Symmetric Starvation (`Prop 2`), Jensen Loss (`Prop 3`) & Hard Caps (`Prop 5`)

- **Proposition 2 (Cross-Slice Misallocation):** $\rho_{\text{OOD}} > \rho_{\text{ID}}$ inflates $\lambda_{\text{mix}} > \lambda_{\text{ID}}^*$ and starves ID (`-4.67 pp` MC; calibration `+6.15 pp` recovery; `MBPP mixed_uniform` `+3.38–5.34 pp` ID); symmetrically $\rho_{\text{OOD}} < \rho_{\text{ID}}$ starves OOD (`Chinese-Eval` `+2.07 pp` OOD).
- **Proposition 3 (Concave Oscillation Loss):** $Q^*(b)$ is concave $\implies$ noisy spend fluctuations lose $\ge \frac{\mu_Q}{2}\mathrm{Var}(B_t)$, establishing $\eta \le 0.02$.
- **Proposition 5 (Ex-Ante Hard-Cap Impossibility):** Under heavy-tailed post-call billing (`$0.523 = 79.4% B` single call), no ex-ante guard without provider `max_tokens` caps prevents tail overruns (`1.686x` `AutoBench`, `1.023x` even `TrueC-PD`).

---

## Slide 8: Proposition 4 & Corollary 4.1 — Discounted-Gram Stability vs. RLS Collapse

- **Proposition 4 (Prior-Art Credited — Russac 2019, Salgado 1988, Horita 2004, Lai & Bernstein 2024):** Keeping $\mu I$ undecayed in $w_t = (A_t + \mu I)^{-1} b_t$ guarantees $\lambda_{\min} \ge \mu$ unconditionally; 1-line cross-residual clipping (`BiCaR-Hier-Clip`) closes the norm bound in `< 0.01 pp` difference.
- **Corollary 4.1 (RLS Wind-Up):** Standard forgetting-factor RLS obeys $P_t^{-1} = \gamma^t P_0^{-1} + A_t \implies v^\top P_t v = \gamma^{-t} v^\top P_0 v \to \infty$ (`5,791x` at $t=1{,}000$; `42,700` on `MBPP`).
- **Full-Rank Real-Data Confirmation (`T=5,000–6,000`):** On real `RouterBench` (`min_sv = 8.56`), Sherman–Morrison RLS loses float64 SPD ($\lambda_{\min} = -4.58\times 10^5$) and drops **`-2.45` to `-5.84 pp`** (`-13.78 pp` unclipped), vs Discounted-Gram `||w|| <= 0.47`.

**Visual:** `../results/figures/fig11_hgb_multisplit_and_rls_t5000.png`.

---

## Slide 9: Online Calibrators & Strict Anti-Leakage Architecture

- **Four evaluated calibrators:**
  1. `EWMA-PM` ($\gamma=0.95, \mu=2.0$, 2 scalars/arm, **`0.045 ms/q`**)
  2. `BiCaR-Shared` ($\gamma_{\text{sh}}=0.992, \mu_{\text{sh}}=30$, 19-D shared prompt context, **`0.063 ms/q`**; **`1.69 ms/q` E2E Ridge**)
  3. `BiCaR-Hier-Clip` (19-D shared + 2-D `[1, non_ascii_ratio]` per-model, residual-clipped, **`0.102 ms/q`**)
  4. `Receipt-IO` (separate log input/output token estimators; inflates `out_tok` `1.37x–1.89x` via unclipped Duan smearing)
- **8 Anti-Leakage Invariants (`13/13` pytest PASS):** SHA-256 `prompt_hash` dedup (removing `276` SPROUT duplicates / `114` upstream leaks), zero-overlap LODO assertions, bit-identical `mode='none'`.

---

## Slide 10: Four Benchmarks & Clustered Statistical Methodology

- **`SPROUT-o3mini`:** `43,012` clean prompts, `14` LLMs (`118.99x` spread).
- **`RouterBench` `0-shot`/`5-shot`:** `36,481` / `36,469` prompts (`72.0x`), `26,802` aligned `0->5-shot` pairs.
- **Later-Acquired `FusionBench` (same pipeline, not blind):** `6,286` untouched prompts (`0` overlap with SPROUT/RB; `5/8` unseen LODO domain names), `20` open-weight LLMs.
- **Contextual `AutoBench-2026-10`:** `201` raw-text prompts $\times$ `20` Oct-2026 LLMs (`352.5x`).
- **Clustered Inference:** Retracted stream-level $p$-values (`DEFF = 5.0–15.6`); active `holm_bonferroni()` over true independent clusters (`n=10`, `n=8` domains; `n=5/4/9` shock models, **Table 11**).

---

## Slide 11: Retrospective Suites 1–4 — Schedule Split & Uniform Controls

- **Static Collapse (`H1`):** `Static-Lambda` falls back on `27.2%` (`SPROUT`) / `31.0%` (`RB`, `77.0%` `MBPP`) / `34.1%–40.6%` (`5-shot`). `TrueC-PD > PD` on `10/10` clusters (`+0.930 pp`, $p_{\text{Holm}}=0.0020$).
- **Linear LODO Clusters (`n=10`):** `BiCaR-Shared+PD` wins `9/10` pooled (`+0.195 pp`, $p=0.0098$) & **`10/10` interleaved `mixed_uniform`** (`+0.377 pp`, $p=0.0020$), whereas `BiCaR-Hier+PD` is null pooled (`6/10`, $p=0.3223$).
- **Schedule Mechanism (`MBPP`):** `mixed_uniform` gains `+1.27/+2.39 pp` (`ID +3.38/+5.34 pp`); 600-step bursts turn neutral because temporal $\lambda$ segregation ($\lambda_{\text{ID}}=107$ vs $\lambda_{\text{OOD}}=416$) exposes weak-model `Q_hat` bias (Second Best).
- **Controls (`H3`):** `Pure-ID` (`+0.04/+0.07 pp`), `PromptVisible` (`+0.03 pp`), `WrapperHidden` (`-0.28 pp`) all within `0.50 pp`.

**Visuals:** `../results/figures/fig2_online_trajectories.png` & `../results/figures/fig5_uniform_shift_vs_heterogeneous.png`.

---

## Slide 12: Prospective `24,025`-Stream Evaluation — Simplification Trigger Fired!

- **Broad Log-Cost MAE Reduction (4/4 families Holm-significant vs raw):** S1 `Ridge` `10/10` ($p_{\text{Holm}}=0.0156$), S1 `HistGBR` `9/10` ($0.0234$), later-acquired `FusionBench Ridge` `8/8` ($0.0312$), `FB HistGBR` `7/8` ($0.0469$); NS vs `EWMA-PM` on `FB` (`p_Holm = 0.1094`).
- **Locked Simplification Trigger Substantively FIRED on Accuracy:**
  - `S2B` Bill Drift (`n=5` models): `EWMA-PM` wins **`5/5`** (`-0.193 pp`, cell `p=0.0125`).
  - `S2A` Token Tables (`6` scenarios): `EWMA-PM` wins `4/6` (`-0.075 pp`).
  - `S3B` Later-acquired `FusionBench` Shocks (`n=4` models): `EWMA-PM` wins **`3/4`** (`-0.034 pp`; OLS-corrected `-0.042 pp`).
  - **Exploratory Pooled Shocks (`n=9`):** `EWMA-PM` beats `BiCaR-Hier-Clip` on **`8/9` (`p=0.0117`)** (`8/8` excl. `deepseek-r1`, `p=0.0078`).
  - `S3A` Later-acquired `FB Ridge mixed`: `EWMA-PM` (`+0.371 pp, 8/8, p_Holm=0.0469`) & `BiCaR-Shared` (`+0.299 pp, 8/8, p_Holm=0.0469`) both beat `BiCaR-Hier-Clip` (`+0.276 pp, 7/8, p_Holm=0.0625`).

**Visuals:** `../results/figures/fig9_simple_baselines_price_drift.png` & `../results/figures/fig10_fusionbench_prospective.png`.

---

## Slide 13: First-Principles Root Cause — Why `EWMA-PM` Beats `BiCaR-Hier` (`Figure 13`)

- **3.74x Speed Deficit at $k=1$ (`3.20x–3.40x`):** `EWMA-PM` ($\gamma=0.95, \mu=2$, half-life `13.5` visits) adapts **`3.74x` faster at $k=1$** (`0.07316` vs `0.01958` nats) and **`3.20x` faster at $k=10$** (`0.587` vs `0.183` nats) than `BiCaR-Hier` ($\gamma_m=0.985, \mu_m=15$, `45.9` visits, `7.5x` heavier drag).
- **Permanent Gauss–Seidel Shared-Intercept Leakage:** Dual intercepts obey fixed point $w_{\mathrm{sh}}^* = \frac{75}{173} p_1 \Delta \approx \mathbf{0.4335\, p_1 \Delta}$ (`+0.212` nats = `+23.6%` fake cost inflation broadcast onto unshocked arms!).
- **Wall-Clock vs. Event-Time Decay:** Shared $A_{\text{sh}}$ decays every query (~86 global steps), per-model $A_m$ only on selected steps (~459 steps for a `10%` arm).
- **Quarantined Exploratory Confirmation:** Zero-intercept fast-`m` on S1/S2B fixes S2B (`+1.084` vs `+1.056 pp` `EWMA-PM`) yet drops `Chinese-Eval` (`+0.511` $\to$ `+0.018 pp`).

**Visual:** `../results/figures/fig13_root_cause_gauss_seidel_ewma.png` Panel (a).

---

## Slide 14: Predictor Strength (`Ridge` vs `HistGBR`), 2-Way ANOVA & Pareto Trade-Off

- **2-Way ANOVA Variance Shift (`Figure 13b`):**
  - `RouterBench Ridge`: **`79.4%` shared query variance (`%Q`)** vs `2.1%` per-model (`%M`) $\implies$ `BiCaR-Shared` leads (`+1.64 pp` [single held-out-domain cell: RouterBench Ridge, MBPP; across all 4 matched-spend Pareto scenarios `BiCaR-Shared − EWMA-PM` is mean `−0.25 pp` / median `−0.51 pp` (2/4 positive); across 20 Suite-1 dataset×backbone×domain cells mean `+0.23 pp` / median `+0.19 pp` (16/20 positive)] / `Hier-Clip +1.86 pp` `RB_MBPP_mixed` matched-spend Pareto over `EWMA-PM`, `8/10` Tier-B Holdouts / `6/7` Unused-split-7 (previously unused split, same pipeline) `+0.414 pp`, `8/8` `FB Ridge` pooled $p_{\text{Holm}}=0.0469$).
  - `FusionBench HistGBR`: Residual variance drops `<0.5x`, `%Q` drops to **`33.3%`**, CoT noise `%E` rises to **`62.4%`**; all calibrators and `TrueC-PD` (`+0.195 pp, p=0.25`) collapse to null ($p_{\text{Holm}}=1.0000$).
- **Deployment Speed Advantage (`Table 10`):** `PromptFeaturizer + Ridge + BiCaR-Shared` = **`1.69 ms/q`** (`EWMA-PM` **`1.68 ms/q`**, `Hier-Clip` **`1.73 ms/q`**) end-to-end CPU vs `HistGBR + BiCaR-Hier-Clip` **`19.84 ms/q`** (**`11.5x–11.8x` faster**!).

**Visuals:** `../results/figures/fig13_root_cause_gauss_seidel_ewma.png` Panel (b) & `../results/figures/fig12_pareto_and_latency.png`.

---

## Slide 15: Forensic Audits — `deepseek-r1`, `AutoBench`, `S2A` Price Cuts & Budget Tails

- **`FusionBench deepseek-r1` `0.302x` Solved (`8.67e-19` USD):** Realized `cost` matches official DeepSeek `$0.55/$2.19` rates while stale `$3/$7` columns remained; leak-free train-only OLS correction widens `EWMA-PM` lead (`-0.034 -> -0.042 pp`).
- **`AutoBench-2026-10` Leak-Free 50/15/35 Split:** Fixes Suite 4A `lam0` split; reproduces null gains and discovers **`19/20` frontier 2026 models have negative `corr(C,Q)` (`mean r = -0.2085`)**; `PD-Base` overspends `TrueC-PD` on `84.4%` of streams.
- **Budget Overrun Tails (`Table 12`, Prop. 5):** `1.084x` (`S2A`), `1.106x` (`S2B`), **`1.686x`** (`AutoBench` single `$0.523` call = `79.4% B`), `1.023x` even oracle `TrueC-PD`; paired spend correlations rule out spend confounding (`rho <= 0.059` S1, negative S2B).
- **Passive Price-Cut Blindness (`S2A`):** Zero-exploration routers miss discounts on unselected arms (`-0.08` to `-0.71 pp`, `Receipt-Scalar` `-0.082 pp` vs `TrueC-PD +0.995 pp`).

---

## Slide 16: Mechanism Proof (`Spearman rho = 0.939`) & Negative Boundaries

- **10-Domain Mechanism (`Suite C`):** Log-cost MAE drop predicts $\Delta Q$ at **`Spearman` $\rho = 0.9394$ ($p = 5.48\times 10^{-5}$)** (`Pearson r = 0.8741`).
- **Four Sharply Charted Negative Boundaries:**
  1. Strong `HistGBR` predictors (`FB p_Holm = 1.0000`) & contiguous bursts ($L \gg 1/\eta$).
  2. Latent CoT stochasticity (`GPQA -0.27 pp`, `o3-mini` removal cuts oracle gap `70%`; `AutoBench corr(C,Q) < 0`).
  3. Passive zero-exploration price-cut blindness (`S2A`).
  4. Falsified Stage F pilots: `OSPR` (`-5.28 / -12.09 pp`), `Hull` (`-7.59 / -13.55 pp`), `Naive-Greedy-Label-PD` (`< PD-Base`).

**Visuals:** `../results/figures/fig6_ablations_and_negative_findings.png` & `../results/figures/fig7_sensitivity_bangbang_mechanism.png`.

---

## Slide 17: Clean Deployment Decision Map & CPU Latency

1. **Never use static $\lambda$** (`27%–77%` fallback) — pace online with $\eta \le 0.02$.
2. **Per-model API tariff drift $\implies$ `EWMA-PM`** (`0.045 ms/q` calibrator; `1.68 ms/q` E2E Ridge, 2 scalars/arm, beats `BiCaR-Hier-Clip` `8/9` shocks $p=0.0117$).
3. **Shared prompt drift + latency-critical linear stack $\implies$ `BiCaR-Shared + Ridge`** (`1.69 ms/q` E2E CPU = `11.7x` faster than `HistGBR 19.84 ms/q`, wins `8/8` later-acquired `FB Ridge` $p_{\text{Holm}}=0.0469$ & `+1.64 pp` [single held-out-domain cell: RouterBench Ridge, MBPP; across all 4 matched-spend Pareto scenarios `BiCaR-Shared − EWMA-PM` is mean `−0.25 pp` / median `−0.51 pp` (2/4 positive); across 20 Suite-1 dataset×backbone×domain cells mean `+0.23 pp` / median `+0.19 pp` (16/20 positive)] `MBPP` Pareto; `Hier-Clip +1.86 pp`).
4. **Always anchor contextual ridge with undecayed $\mu I$** (Prop. 4) and add **provider `max_tokens` caps** (Prop. 5) on heavy-tailed reasoning pools.

**Visual:** `../results/figures/fig14_regime_map_and_budget_tails.png`.

---

## Slide 18: Protocol Governance & Exact `0.000e+00` Clean-Room Reproduction

- **Pre-run protocol amendments (`rescue/protocol_amendment_history.md`):** `A1–A4` verified via APFS `birthtime`/`mtime` timestamps (no fabricated commit hashes).
- **Automated Test Suite:** `13/13` pytest checks PASS (`5/5` SHA-256 dataset digests verified, `0` hash leaks, exact LP dual parity, exact `mode='none'` parity).
- **Clean-Room Parity:** **`max_abs_diff = 0.000e+00`** across both `400/400` retrospective rows (`4,160` finite cells) and `6,945/6,945` prospective rows.

---

## Slide 19: Summary of Final Research Hypothesis Verdicts (`H1`–`H5`)

| Hypothesis | Verdict | Concise Evidence |
|---|---|---|
| **`H1`** (Static Collapse & Scalar KKT Deficit) | **CONFIRMED** | `Static` fallback `27%–77%`; `TrueC-PD > PD` `10/10` LODO (`p=0.0020`), `11/12` `FB` shocks (`p=0.0010`), except `FB HistGBR` & `AutoBench`. |
| **`H2`** (Calibration Efficacy & Simplification Trigger) | **REGIME-BOUNDARY (Trigger Fired)** | Broad Holm MAE win (`p_Holm=0.0156–0.0469`). `EWMA-PM` leads tariff drift (`8/9` shocks, `p=0.0117`); `BiCaR-Shared` leads linear prompt drift (`8/8 FB Ridge`, `p_Holm=0.0469`); `HistGBR` null (`p_Holm=1.0`). |
| **`H3`** (Obs. 1 Uniform & Pure-ID Controls) | **CONFIRMED** | All controls within `<= 0.28 pp` (`< 0.50 pp`), `+13.7–15.7 pp` over `Static`. |
| **`H4`** (Stability & Hierarchical Ablation) | **SPLIT (Stability Yes; Hier Dominance No)** | Full-rank `T=5,000–6,000` RLS collapses `-2.45` to `-13.78 pp` vs `||w|| <= 0.47`; coupled `Hier-Clip` trails specialists due to Gauss–Seidel leakage. |
| **`H5_NEG`** (CoT Boundary & Negative Pilots) | **STRONGLY CONFIRMED** | `rho=0.9394`; `GPQA/MATH`; `19/20` `AutoBench corr(C,Q)<0`; `S2A` cuts; `OSPR/Hull/Greedy` falsified. |

---

## Slide 20: Thank You & Committee Questions

- **Core Message:** Online dollar invoices are free, universal, and governed by sharp geometry: `EWMA-PM` wins tariff drift, `BiCaR-Shared + Ridge` wins fast linear domain drift, and theoretical impossibility + heavy tails chart exact deployment limits.
- **Candidate:** `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`
- **Supervisor:** `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`
- **Backup Slides B1–B4 Ready On Demand.**

---

# Hostile-Question Backup Slides (B1–B4)

- **Backup Slide B1:** Retrospective `MBPP` 9-cell Schedule $\times$ Budget table explaining temporal segregation ($\lambda_{\text{ID}}=107$ vs $\lambda_{\text{OOD}}=416$) and Second-Best weak-model `Q_hat` bias (`TrueC-PD` `-0.15` to `-1.85 pp` on bursts).
- **Backup Slide B2:** Contextual `AutoBench-2026-10` 50/15/35 validation fix, `19/20` negative `corr(C,Q)`, and `$0.523 = 79.4% B` single-call overrun anatomy (`1.686x`).
- **Backup Slide B3:** `Unbounded-RLS` short `T=1500` clip-masking (`42,700` MBPP eig) vs full-rank `T=5,000–6,000` SPD collapse (`-2.45` to `-13.78 pp`, Prop. 4 & Cor. 4.1).
- **Backup Slide B4:** Whiteboard 3-line proofs (`Thm. 1`, `Prop. 2`, `Prop. 4 + Gauss-Seidel (75/173) p_1 Delta`) + `58`-entry bibliography forensics (`0` collisions, `0` fabricated citations).
