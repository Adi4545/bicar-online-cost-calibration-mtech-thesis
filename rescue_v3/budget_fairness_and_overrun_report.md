# Budget Fairness, Tail Overruns & AutoBench Forensics Report (Rescue v3.0)

**Document ID:** `rescue_v3/budget_fairness_and_overrun_report.md`  
**Audit Date:** 2026-11-26  
**Source Artifacts:** `rescue_v3/table12_budget_overrun_tails.md`, `rescue_v3/fig14_regime_map_and_budget_tails.png`, `rescue_v3/suite4a_val_split_sensitivity.csv`, `rescue_v3/v3_diagnostics_summary.json`.

---

## 1. Mandatory Retraction of False Hard-Cap Claims

Prior drafts of the paper and thesis stated that the online routing framework enforced a "strict hard budget cap" and that worst-case spend ratio remained `max B/b <= 1.063`. Both statements are **retracted**:

1. **Across all 7 completed rescue suites (`24,025` rows) and 4 original main suites**, median spend sits cleanly at `0.95–1.00`, but **tail overruns exceed `1.063`** on four suites:
   - **S2A Token-Table (`SPROUT`):** `BiCaR-Hier-Clip` `max B/b = 1.0842` (`4.4%` of streams `>1.05`), `EWMA-PM = 1.0821` (`2.2% >1.05`), `BiCaR-Shared = 1.0638`, `PD-Base = 1.0492`.
   - **S2B Bill Drift:** `BiCaR-Hier-Clip` `max B/b = 1.1056` (`1.3% >1.05`, `0.4% >1.10`), `BiCaR-Shared = 1.0957`, `PD-Base = 1.0724`, `EWMA-PM = 1.0714`.
   - **S4A AutoBench Contextual (`2026-10` Reasoning Models):** `BiCaR-Hier-Clip` **`max B/b = 1.6860`** (`4.7% >1.10`), `EWMA-PM = 1.6229`, `BiCaR-Shared = 1.6202`, `PD-Base = 1.5313`, and even oracle **`TrueC-PD = 1.0233`** (`1.2% >1.02`).
   - **S5 Pareto Sweep:** `EWMA-PM = 1.1265`, `BiCaR-Shared = 1.0953`, `PD-Base = 1.0948`, `BiCaR-Hier-Clip = 1.0789`.
   - **Orig Main S3 (3-Bench Shocks):** `Pathwise-Pacer = 1.2692`, `PD-Base = 1.2267`, `EMA-Pacer = 1.1709`.

*(Complete quantile table across all suites: `mean`, `median`, `p95`, `p99`, `max`, `>2%`, `>5%`, `>10%`, and `fallback %` is in `rescue_v3/table12_budget_overrun_tails.md` and plotted in `fig14b`.)*

---

## 2. Exact Forensic Replay & Ex-Ante Hard-Cap Impossibility (Proposition 5)

Why do tail overruns occur even with a reserve guard, and why did even `TrueC-PD` hit `1.0233` on AutoBench?

1. **Exact Replay of `1.0842` (S2A) and `1.1056` (S2B):** On `SPROUT` tight-budget streams ($B \approx \$1.38$ over $T = 1200$ queries), a **single** `o3-mini` reasoning call costs **`$0.137`** (`9.9%` of total stream budget $B$ on S2A) or **`$0.167`** (`12.1%` of total $B$ on S2B) after a `3x–5x` shock—far exceeding its ex-ante predicted cost. The reserve guard triggers *after* that invoice lands, so the realized single-step jump already pushes total spend past $1.08\times$–$1.10\times B$.
2. **Exact Replay of `1.6860` (S4A AutoBench):** On tight-budget 400-query reasoning streams ($B \approx \$0.659$), a **single** `Gpt-5.6-sol` reasoning trace costs **`$0.523`** (**`79.4%` of the entire 400-query stream budget!**). When that call is dispatched near budget exhaustion because ex-ante cost prediction cannot foresee a massive latent Chain-of-Thought loop, total stream spend jumps straight to `1.686x B`.
3. **Exact Replay of `TrueC-PD = 1.0233` (S4A):** The reserve guard in `src/bicar_online.py` permits a call whenever `remaining_budget - 1.15 * c_est >= future_min_reserve`, allowing up to `15%` slack on a single large call near the end of the horizon.
4. **Proposition 5 (Ex-Ante Hard-Cap Impossibility):** In any online LLM routing system where realized post-call billing $c_t$ is revealed only ex-post and satisfies $\sup_t c_t > \epsilon B$ with unbounded/heavy-tailed reasoning tokens, **no ex-ante routing policy without provider-side `max_tokens` enforcement or prepaid API hard stops can guarantee $B_{\text{spent}} \le B$ almost surely.** Therefore, the router's guard is accurately renamed a **soft ex-ante reserve guard**.

---

## 3. Spend-Confounding Audit: Do Calibrators Win Merely by Overspending?

A critical fairness check (Section 15) is whether accuracy gains of `EWMA-PM`, `BiCaR-Shared`, or `BiCaR-Hier-Clip` over `PD-Base` are confounded by spending more budget (`dBR = BR_cal - BR_PD`). Across every paired stream in `Module A`:

| Suite & Comparison | Paired Streams ($N$) | Mean $\Delta Q$ | Mean $\Delta(B/b)$ | Pearson $r(\Delta Q, \Delta B/b)$ | Spearman $\rho$ ($p$-value) | Spend Confounding Verdict |
|---|---:|---:|---:|---:|---:|---|
| **S1 `BiCaR-Shared` vs `PD-Base`** | `1,080` | `+0.229 pp` | `+0.0015` (`+0.15%`) | `+0.085` | `+0.048` (`p=0.114` NS) | **RULED OUT** |
| **S1 `BiCaR-Hier-Clip` vs `PD-Base`** | `1,080` | `+0.159 pp` | `+0.0021` (`+0.21%`) | `+0.088` | `+0.059` (`p=0.051` NS) | **RULED OUT** |
| **S2B `EWMA-PM` vs `PD-Base`** | `225` | **`+0.781 pp`** | `+0.0009` (`+0.09%`) | `+0.023` | `-0.121` (`p=0.069` NS) | **RULED OUT** |
| **S2B `BiCaR-Hier-Clip` vs `PD-Base`** | `225` | `+0.588 pp` | `+0.0012` (`+0.12%`) | `-0.185` | **`-0.215` (`p=0.0012`)** | **ANTI-CONFOUNDED** (better quality coincides with *lower* spend!) |
| **S3A `EWMA-PM` vs `PD-Base`** | `960` | `+0.223 pp` | `+0.0003` (`+0.03%`) | `-0.015` | `-0.011` (`p=0.729` NS) | **RULED OUT** |
| **S3A `BiCaR-Hier-Clip` vs `PD-Base`** | `960` | `+0.220 pp` | `+0.0004` (`+0.04%`) | `-0.012` | `-0.015` (`p=0.645` NS) | **RULED OUT** |
| **S4A `TrueC-PD` vs `PD-Base`** | `320` | `-0.321 pp` | **`-0.0287` (`-2.87%`)** | `-0.191` | **`-0.139` (`p=0.0128`)** | **REVERSE CONFOUNDED ON AUTOBENCH** (`PD-Base` overspends `TrueC-PD` on `84.4%` of streams!) |

**Matched-Spend Pareto (`Suite 5`, `700` rows):** On `RB_MBPP_mixed` (shared contextual regime), `BiCaR-Shared` (`+1.936 pp`) and `BiCaR-Hier-Clip` (`+1.954 pp`) dominate `EWMA-PM` (`+0.079 pp`) along the entire matched-spend Pareto curve; on `SP_Shock_o3mini_5x` (tariff shock regime), `EWMA-PM` dominates across budgets. Thus matched-spend Pareto frontiers confirm the exact same regime boundary without spend artifacts.

---

## 4. AutoBench-2026-10 Forensics: Leak-Free Validation Split (`Module C`) & Negative `corr(C, Q)`

The Phase-1 Hostile Reviewer discovered two critical findings on Suite 4A (`AutoBench-2026-10`, `800` prompts × `20` frontier 2026 reasoning LLMs):

1. **In-Sample `lam0` Calibration Bug (`run_rescue_experiments.py:614`):** The original Suite 4A runner calibrated the initial dual multiplier `lam0` using all `800` queries (`C_all`) rather than a held-out validation split.
2. **Structural Negative Cost-Quality Correlation (`19/20` Models):** On AutoBench reasoning tasks, **`19 out of 20` frontier LLMs exhibit negative within-model correlation between realized cost and correctness** (`mean r = -0.2085`; e.g., `Minimax-m3: r = -0.3846`, `Grok-4.3: r = -0.3841`, `Hy3: r = -0.3678`, `Gpt-oss-120b: r = -0.3364`, `Muse-glimmer-30b: r = -0.3275`, `GLM-5.3: r = -0.3041`; sole mildly positive model: `Gpt-5.6-luna: r = +0.0462`). **Physical Explanation:** When a reasoning LLM gets stuck on a hard problem, it burns massive chain-of-thought thinking tokens and *still fails*, whereas clean correct solutions terminate quickly!

### Leak-Free 50/15/35 Split Sensitivity Results (`rescue_v3/suite4a_val_split_sensitivity.csv`)

Re-running Suite 4A with strict disjoint **50% train / 15% validation (`lam0` only) / 35% test** splits across all budgets and seeds yields:

| Backbone | Method | Leak-Free Post-Q | Mean $B/b$ | Max $B/b$ | Streams $> 1.05$ |
|---|---|---:|---:|---:|---:|
| **`Ridge`** | `PD-Base` | `0.93347` | `0.9060` | `1.4013` | `10.6%` |
| **`Ridge`** | `EWMA-PM` | `0.93310` | `0.9069` | `1.3959` | `10.0%` |
| **`Ridge`** | `BiCaR-Hier-Clip` | `0.93274` | `0.9015` | `1.3970` | `8.8%` |
| **`Ridge`** | `BiCaR-Shared` | `0.93265` | `0.9067` | `1.3866` | `9.4%` |
| **`Ridge`** | `TrueC-PD` (Oracle) | `0.93153` | **`0.8735`** | **`1.0264`** | **`0.0%`** |
| **`HistGBR`** | `PD-Base` | `0.92864` | `0.8820` | `1.2713` | `3.1%` |
| **`HistGBR`** | `BiCaR-Shared` | `0.92724` | `0.8849` | `1.6607` | `3.1%` |
| **`HistGBR`** | `BiCaR-Hier-Clip` | `0.92651` | `0.8893` | `1.6527` | `3.8%` |
| **`HistGBR`** | `EWMA-PM` | `0.92600` | `0.8851` | `1.6529` | `2.5%` |
| **`HistGBR`** | `TrueC-PD` (Oracle) | `0.92657` | **`0.8622`** | **`1.0320`** | **`0.0%`** |

**Verdict:** Eliminating the `lam0` leakage bug leaves the scientific conclusion 100% intact and clarifies a major **Boundary Condition #4** for the research: on modern long-CoT reasoning benchmarks where single traces consume up to `79%` of stream budget and `corr(C, Q) < 0` on `19/20` models, ex-ante billing calibration yields **zero quality improvement** (`TrueC-PD` itself achieves `0.9266–0.9315` vs `PD-Base` `0.9286–0.9335`, though oracle cost knowledge cuts spend by `2–3%` and eliminates all `>5%` budget overruns).
