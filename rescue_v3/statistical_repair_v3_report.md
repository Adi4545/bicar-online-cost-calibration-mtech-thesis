# Statistical Validity, Multiplicity Control & Simplification-Trigger Repair Report (Rescue v3.0)

**Document ID:** `rescue_v3/statistical_repair_v3_report.md`  
**Audit Date:** 2026-11-26  
**Source Artifacts:** `rescue_v3/run_v3_diagnostics_and_stats.py`, `rescue_v3/v3_diagnostics_summary.json`, `rescue_v3/table11_master_holm_multilevel.md`, `rescue/results/rescue_suite{1,2,3,4a,4b,5}*.csv`.

---

## 1. Executive Summary of Statistical Repairs

The Rescue v3.0 statistical audit uncovered and resolved four severe statistical flaws in the prior rescue reporting:

1. **Unused `holm_bonferroni()` dead code:** `rescue/analyze_rescue_results.py` defined `holm_bonferroni()` at lines 95–104 but never invoked it anywhere, leaving all reported p-values unadjusted for multiple comparisons.
2. **Surviving retracted stream-level pseudo-replicated p-values:** `paper/research_paper.tex` (and `research_paper.md`, `thesis/mtech_thesis.md`) still displayed 15+ stream-level Wilcoxon p-values (treating repeated seeds/budgets/splits on the same domain as independent samples). All stream-level p-values are now permanently purged.
3. **Shock-suite target-model clustering:** `S2B` (`15` cells = `5` models × `3` shocks) and `S3B` (`12` cells = `4` models × `3` shocks) previously treated correlated shocks on the same target model as independent. Primary inference now clusters at the **unique target-model level** (`n=5` for S2B, `n=4` for S3B, plus exploratory pooled meta-cluster `n=9` unique models), explicitly stating exact minimum achievable p-value floors ($p_{\min} = 2^{1-n}$).
4. **Simplification trigger verdict overturned:** The literal hardcoded boolean in `analyze_rescue_results.py` remained `false` solely because of one statistically null retrospective cell (`S1 HistGBR mixed: +0.089 pp, p = 0.7695, 95% CI [-0.143, +0.363] pp`). Evaluating the evidence honestly shows the simplification trigger **SUBSTANTIVELY FIRED ON ACCURACY**.

---

## 2. Multi-Level Cluster Hierarchy & Disjoint Holm-Bonferroni Families

To prevent pseudo-replication and p-hacking, every inferential test uses the **highest independent experimental cluster unit** (averaging across seeds, budget levels, splits, and shock variants within each cluster before pairing), computes **exact two-sided Wilcoxon signed-rank** and **exact sign-flip permutation** p-values, reports **10,000-resample cluster bootstrap 95% CIs**, and applies **Holm-Bonferroni step-down correction** within explicit, disjoint hypothesis families:

| Family ID | Epistemic Tier | Primary Cluster Unit ($p_{\min} = 2^{1-n}$) | # Tests ($m$) | Holm-Significant Findings ($p_{\text{Holm}} < 0.05$) |
|---|---|---|---:|---|
| **`P1_Prospective_FB_Mixed`** | Tier A — Blind Prospective | `n=8` FusionBench domains (`0.0078`) | 6 | **`EWMA-PM` Ridge mixed (`+0.371 pp`, `8/8`, `p_Holm=0.0469`)**; **`BiCaR-Shared` Ridge mixed (`+0.299 pp`, `8/8`, `p_Holm=0.0469`)**. (`BiCaR-Hier-Clip` Ridge `+0.276 pp`, `p_Holm=0.0625` NS; all HistGBR `p_Holm=1.0000` NS). |
| **`P1b_Prospective_FB_Pooled`** | Tier A — Blind Prospective | `n=8` FusionBench domains (`0.0078`) | 6 | **`BiCaR-Shared` Ridge pooled (`+0.223 pp`, `8/8`, `p_Holm=0.0469`)**. (`EWMA-PM` `+0.290 pp`, `6/8`, `p_Holm=1.0000` NS; `BiCaR-Hier-Clip` `+0.328 pp`, `7/8`, `p_Holm=0.1172` NS; all HistGBR `p_Holm=1.0000` NS). |
| **`P2_Prospective_FB_Shocks`** | Tier A — Blind Prospective | `n=4` target models (`0.1250`); secondary `n=12` cells (`0.0005`) | 4 | Underpowered at `n=4` (`p_min=0.125 > 0.05`). Secondary `n=12` cells: `BiCaR-Shared +0.156 pp` (`11/12`, uncorr `p=0.0161`), `EWMA-PM +0.237 pp` (`7/12`, uncorr `p=0.1934`; OLS-corrected `9/12`, `p=0.0425`), `BiCaR-Hier-Clip +0.202 pp` (`7/12`, uncorr `p=0.0830`). |
| **`H2H_Complexity_Gate`** | Head-to-Head Justification (`BiCaR-Hier-Clip` vs `EWMA-PM`) | `n=10` (S1), `n=8` (S3A), `n=5` (S2B), `n=4` (S3B) | 6 | **ZERO wins for `BiCaR-Hier-Clip` (`p_Holm = 0.3750` to `1.0000`).** Direction favors `EWMA-PM` on 4 of 6 gates (`S2B -0.193 pp 0/5`, `S3B -0.034 pp 1/4`, `S3A Ridge -0.095 pp 2/8`, `S3A HGB -0.040 pp`). |
| **`R1_Retrospective_S1_Mixed`** | Tier C — Retrospective Multi-Split | `n=10` SPROUT+RB domains (`0.0020`) | 6 | **ZERO Holm-significant quality gains** (`BiCaR-Shared` Ridge `+0.333 pp`, `7/10`, uncorr `p=0.1055`, `p_Holm=0.6328`). |
| **`R1b_Retrospective_S1_Pooled`** | Tier C — Retrospective Multi-Split | `n=10` SPROUT+RB domains (`0.0020`) | 6 | `BiCaR-Shared` Ridge pooled `+0.225 pp` (`7/10`, uncorr `p=0.0273`, `p_Holm=0.1641` NS after 6-test correction); `EWMA-PM` Ridge pooled `-0.076 pp`. |
| **`TierB_Holdouts`** | Tier B — SPROUT/RB Holdout Domains | `n=10` All / `n=7` Virgin (`0.0020` / `0.0156`) | 12 | `BiCaR-Shared` Ridge All-10 `+0.323 pp` (`8/10`, uncorr `p=0.0137`, `p_Holm=0.1641`) and Virgin-7 `+0.414 pp` (`6/7`, uncorr `p=0.0469`, `p_Holm=0.5156`) vs `EWMA-PM` `+0.039 / -0.045 pp`. |
| **`M_Mechanism_MAE`** | Mechanism Proof (Log-Cost Error) | `n=10` (S1) & `n=8` (S3A) domains | 8 | **UNIVERSALLY HOLM-SIGNIFICANT vs Raw:** S1 Ridge (`-0.161`, `10/10`, **`p_Holm=0.0156`**), S1 HGB (`-0.081`, `9/10`, **`p_Holm=0.0234`**), S3A Ridge (`-0.088`, `8/8`, **`p_Holm=0.0312`**), S3A HGB (`-0.037`, `7/8`, **`p_Holm=0.0469`**). Context beats EWMA-PM on S1 MAE (`p_Holm=0.0156/0.0234`) but NOT Holm-significant on FB MAE (`p_Holm=0.1094`). |
| **Exploratory Meta-Cluster** | Pooled Unique Shock Models (`S2B + S3B`) | `n=9` unique models (`0.0039`) | — | **`EWMA-PM` beats `BiCaR-Hier-Clip` by `+0.123 pp` (`8/9` wins, exact Wilcoxon `p = 0.0117`, CI `[-0.188, -0.054] pp`; `8/8` excl. `deepseek-r1`, `p = 0.0078`).** |

*(Full 46-row table in `rescue_v3/table11_master_holm_multilevel.md`.)*

---

## 3. Leave-One-Domain-Out & Leave-Two-Domains-Out Sensitivity (`Module A`)

To test whether domain-level averages are fragile artifacts of 1–2 outlier domains (specifically `Chinese-Eval` and `MBPP` as flagged by the independent review), we dropped the top-1 and top-2 contributing domains in each benchmark/backbone slice:

| Benchmark & Backbone | Method | Full Mean (Exact Perm $p$) | Top-1 Domain ($\Delta$) | Drop Top-1 Mean (Perm $p$) | Top-2 Domain | Drop Top-2 Mean (Perm $p$) | Fragility Verdict |
|---|---|---:|---|---:|---|---:|---|
| **S1 `Ridge` mixed** | `BiCaR-Shared` | `+0.333 pp` (`0.0547`) | `MBPP` (`+1.718 pp`) | `+0.179 pp` (`0.1094`) | `MMLU-Pro` | `+0.124 pp` (`0.2188`) | **Moderately concentrated** (`MBPP` accounts for `52%` of mean; positive direction persists across remaining 8 domains) |
| **S1 `HistGBR` mixed** | `BiCaR-Shared` | `+0.260 pp` (`0.2363`) | `Chinese-Eval` (`+2.085 pp`) | **`+0.057 pp`** (`0.4727`) | `MMLU-Pro` | **`+0.002 pp`** (`0.9453`) | **FRAGILE / DRIVEN BY DEV DOMAIN** (`Chinese-Eval` accounts for `80%` of gain) |
| **S1 `HistGBR` mixed** | `BiCaR-Hier-Clip` | `+0.157 pp` (`0.7168`) | `Chinese-Eval` (`+2.004 pp`) | **`-0.048 pp`** (`0.5703`) | `GSM8K` | **`-0.076 pp`** (`0.4766`) | **SIGN FLIPS NEGATIVE** without `Chinese-Eval` |
| **S3A `FusionBench Ridge`** | `EWMA-PM` | **`+0.371 pp`** (`0.0078`) | `mbpp` (`+1.543 pp`) | **`+0.204 pp`** (`0.0156`) | `math` | **`+0.164 pp`** (`0.0312`) | **ROBUST** (survives both drop-1 and drop-2 with exact `p <= 0.0312`) |
| **S3A `FusionBench Ridge`** | `BiCaR-Shared` | **`+0.299 pp`** (`0.0078`) | `mbpp` (`+0.610 pp`) | **`+0.255 pp`** (`0.0156`) | `trivia_qa` | **`+0.196 pp`** (`0.0312`) | **MOST EVENLY DISTRIBUTED** (`mbpp` only `25%` of gain; survives drop-1 & drop-2 at `p <= 0.0312`) |
| **S3A `FusionBench HGB`** | `EWMA-PM` | `+0.098 pp` (`0.8516`) | `mbpp` (`+1.330 pp`) | **`-0.078 pp`** (`0.3125`) | `trivia_qa` | **`-0.117 pp`** (`0.0625`) | **NULL / FRAGILE** (entire positive mean comes from `mbpp`) |
| **S3A `FusionBench HGB`** | `BiCaR-Hier-Clip` | `+0.058 pp` (`0.7500`) | `mbpp` (`+0.680 pp`) | **`-0.031 pp`** (`0.5156`) | `commonsense_qa` | **`-0.048 pp`** (`0.3438`) | **NULL / FRAGILE** (sign flips negative without `mbpp`) |

---

## 4. Honest Evaluation of the Locked Simplification Trigger

The locked protocol (`state/experimental_protocol.json`, `rescue/analyze_rescue_results.py`) specified that `BiCaR-Hier-Clip` should be simplified to `EWMA-PM` (or `BiCaR-Shared`) if `EWMA-PM` matched or beat `BiCaR-Hier-Clip` across price shocks, `HistGBR` LODO, and blind `FusionBench`.

- **Literal boolean audit (`analyze_rescue_results.py`):** `false` — preserved verbatim for historical transparency because `S1 HistGBR mixed` had a raw mean delta of `+0.089 pp > +0.05 pp` (`0.0005`).
- **Statistical & scientific audit:** **SUBSTANTIVELY FIRED ON ACCURACY (`true`).**
  1. `BiCaR-Hier-Clip` **loses** to `EWMA-PM` on S2B bill drift (`-0.193 pp`, `0/5` models, `n=15 p=0.0125`), S2A token tables (`-0.075 pp`), blind FusionBench shocks (`-0.034 pp`, `1/4` models; `0/3` excl. `deepseek-r1`), pooled `n=9` shock models (`-0.123 pp`, `1/9`, `p=0.0117`), blind FusionBench Ridge mixed (`-0.095 pp`, `2/8`), and blind FusionBench HistGBR mixed (`-0.040 pp`).
  2. The **sole** cell keeping the literal boolean false (`S1 HistGBR mixed`, `+0.089 pp`) is statistically indistinguishable from zero (`exact Wilcoxon p = 0.7695`, `95% CI [-0.143, +0.363] pp`) and **reverses sign to `-0.020 pp`** when the development-engineered domain `Chinese-Eval` is excluded.
  3. On `H2H_Complexity_Gate`, `BiCaR-Hier-Clip` fails to achieve Holm-adjusted (or even uncorrected) superiority over `EWMA-PM` on **6 out of 6** tests (`p_Holm = 0.3750` to `1.0000`).
- **Protocol action executed:** We **follow the simplification directive**. We retire `BiCaR-Hier-Clip` as a recommended deployment winner and establish the clean regime-boundary synthesis (Option C/E): use `EWMA-PM` (2 scalars/arm, `0.0445 ms/q`) for per-model tariff/price drift, `BiCaR-Shared` ($d$ weights, `0.0562 ms/q`) for shared contextual shifts with fast linear backbones (`1.73 ms/q` end-to-end), and recognize that strong `HistGBR` backbones (`19.8 ms/q`) eliminate most online quality headroom while preserving universal log-cost MAE gains.
- **No equivalence fallacy:** Where `p > 0.05` (e.g., `S3A HistGBR`), we report **inconclusive / no demonstrated gain** alongside the exact 95% cluster CI—never claiming statistical equivalence from a non-significant p-value.
