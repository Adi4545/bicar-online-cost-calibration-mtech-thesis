# APPENDICES — M.TECH DISSERTATION (SYNCHRONIZED)

**Companion Volume to:** `thesis/mtech_thesis.md`  
**Title:** *Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength*  
**Evidence Policy:** Every numerical entry below is strictly `[OBSERVED]` from local SHA-256-verified Parquet datasets, `rescue/results/rescue_suite*.csv`, `rescue_v3/v3_diagnostics_summary.json`, `rescue/omega_inf_diagnostics/diagnostics_summary.json`, `results/tables/table*.md`, `experiments/configurations/frozen_config.yaml`, and `state/capability_report.json` or `[SOURCED]` from pinned upstream repositories. Earlier unclustered stream-level pseudo-replicated $p$-values (`n=450, 280`; which suffered clustering inflation $\mathrm{DEFF}=5.0\text{--}15.6$) are permanently retracted as primary inferential evidence and replaced by domain/model-clustered Holm-Bonferroni inference below.

---

# APPENDIX A: COMPLETE MODEL PORTFOLIOS, PRICING PROVENANCE & SHOCK SPECIFICATIONS

## A.1 `SPROUT-o3mini` Complete 14-Model Portfolio & Official CARROT Pricing Schedule

**Pricing Provenance:** Official CARROT repository (`https://github.com/somerstep/CARROT`, `demo/router.py` lines 97–106, commit SHA `970436bbae122eb8fe8f0a4e902ec26ebe0b6f6d`, cross-checked against `arXiv:2502.03261`, stored in `data/metadata/sprout_pricing.json`).  
**Exact Realized Dollar Cost Formula:** $\text{cost\_usd}(x, m) = \big(\text{in\_tok}(x, m)\cdot p_{\text{in}}(m) + \text{out\_tok}(x, m)\cdot p_{\text{out}}(m)\big) / 10^6$.  
**Sample Basis:** `43,012` clean deduplicated prompts (`0` zero-cost rows; `max/min mean cost = 118.99x`).

| Model ID (14 LLMs) | In Price (USD/1M) | Out Price (USD/1M) | Out/In Ratio | Mean Score | Mean Cost (USD) | Median Cost (USD) | P95 Cost (USD) | P99 Cost (USD) | Max Cost (USD) | Mean Out Tok |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wxai-llama-3-2-3b-instruct` | `0.06` | `0.06` | `1.0x` | `0.6314` | `0.000064` | `0.000034` | `0.000498` | `0.000510` | `0.001450` | `853.9` |
| `wxai-llama-3-2-1b-instruct` | `0.06` | `0.06` | `1.0x` | `0.4616` | `0.000066` | `0.000035` | `0.000497` | `0.000508` | `0.001473` | `878.8` |
| `wxai-granite-3-2b-instruct-8k-max-tokens` | `0.10` | `0.10` | `1.0x` | `0.5536` | `0.000085` | `0.000068` | `0.000148` | `0.000835` | `0.002115` | `574.2` |
| `wxai-granite-3-8b-instruct-8k-max-tokens` | `0.20` | `0.20` | `1.0x` | `0.6592` | `0.000150` | `0.000129` | `0.000256` | `0.000985` | `0.004228` | `478.4` |
| `wxai-llama-3-1-8b-instruct` | `0.20` | `0.20` | `1.0x` | `0.6898` | `0.000243` | `0.000112` | `0.001664` | `0.001704` | `0.003785` | `995.4` |
| `openai-gpt-4o-mini` | `0.15` | `0.60` | `4.0x` | `0.8089` | `0.000341` | `0.000319` | `0.000659` | `0.000977` | `0.004990` | `521.5` |
| `wxai-mixtral-8x7b-instruct-v01` | `0.60` | `0.60` | `1.0x` | `0.6168` | `0.000374` | `0.000310` | `0.000722` | `0.001705` | `0.012505` | `403.4` |
| `wxai-llama-3-3-70b-instruct` | `0.90` | `0.90` | `1.0x` | `0.8063` | `0.000551` | `0.000431` | `0.001131` | `0.002382` | `0.016964` | `335.8` |
| `aws-titan-text-premier-v1` | `0.50` | `1.50` | `3.0x` | `0.5801` | `0.000564` | `0.000475` | `0.001292` | `0.002401` | `0.010087` | `309.1` |
| `wxai-llama-3-1-70b-instruct` | `0.90` | `0.90` | `1.0x` | `0.8104` | `0.000717` | `0.000448` | `0.001293` | `0.007555` | `0.016862` | `576.3` |
| `wxai-llama-3-405b-instruct` | `3.50` | `3.50` | `1.0x` | `0.7764` | `0.002013` | `0.001575` | `0.003820` | `0.014130` | `0.065695` | `298.9` |
| `openai-gpt-4o` | `2.50` | `10.00` | `4.0x` | `0.8471` | `0.004926` | `0.004385` | `0.009478` | `0.016630` | `0.083460` | `446.3` |
| **`openai-o3-mini`** | `1.10` | `4.40` | `4.0x` | **`0.9060`** | `0.005486` | `0.004180` | `0.015483` | **`0.031055`** | `0.042417` | **`1,200.8`** |
| `aws-claude-3-5-sonnet-v1` | `3.00` | `15.00` | `5.0x` | `0.8306` | **`0.007668`** | `0.006249` | `0.014815` | `0.019923` | `0.063732` | `469.2` |

## A.2 `RouterBench` Complete 11-Model Portfolio (`0-shot`, `5-shot`, Exact `4.87x–4.94x` Shift Ratios)

**Provenance:** `withmartian/routerbench` (`MIT` license, commit `784021482c3f320c6619ed4b3bb3b41a21424fcb`). `36,481` clean 0-shot prompts, `36,469` clean 5-shot prompts, and `26,802` deduplicated (`5,361` test-split) aligned shifted queries across 4 tasks (`ARC-Challenge`, `HellaSwag`, `MMLU`, `Winogrande`) with tight `1.43%` cross-model uniformity (`4.8726x–4.9423x`).

| Model ID (11 LLMs) | 0-shot Score | 0-shot Mean / Med / P99 Cost (USD) | 5-shot Score | 4-Task Ratio `mean5/mean0` | Suite 4A `te_p` Ratio |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `mistralai/mistral-7b-chat` | `0.3061` | `0.000046 / 0.000037 / 0.000125` | `0.4998` | **`4.9256x`** | `4.9532x` |
| `WizardLM/WizardLM-13B-V1.2` | `0.4311` | `0.000073 / 0.000056 / 0.000212` | `0.5391` | **`4.9257x`** | `4.9532x` |
| `mistralai/mixtral-8x7b-chat` | `0.5471` | `0.000135 / 0.000113 / 0.000358` | `0.6504` | **`4.9266x`** | `4.9542x` |
| `meta/code-llama-instruct-34b-chat` | `0.2022` | `0.000172 / 0.000140 / 0.000465` | `0.5041` | **`4.9263x`** | `4.9538x` |
| `zero-one-ai/Yi-34B-Chat` | `0.6475` | `0.000186 / 0.000148 / 0.000555` | `0.7152` | **`4.9423x`** | `4.9700x` |
| `meta/llama-2-70b-chat` | `0.3287` | `0.000203 / 0.000172 / 0.000533` | `0.6059` | **`4.9336x`** | `4.9609x` |
| `claude-instant-v1` | `0.5984` | `0.000233 / 0.000152 / 0.000820` | `0.5899` | **`4.8954x`** | `4.9232x` |
| `gpt-3.5-turbo-1106` | `0.6193` | `0.000243 / 0.000188 / 0.000771` | `0.6867` | **`4.9044x`** | `4.9319x` |
| `claude-v1` | `0.6301` | `0.002145 / 0.001528 / 0.007098` | `0.6480` | **`4.9017x`** | `4.9292x` |
| `claude-v2` | `0.6358` | `0.002418 / 0.001560 / 0.008448` | `0.5116` | **`4.9096x`** | `4.9368x` |
| **`gpt-4-1106-preview`** | **`0.7815`** | **`0.003292` / `0.001930` / `0.013460`** | **`0.8048`** | **`4.8726x`** | `4.9005x` |

## A.3 Later-Acquired `FusionBench` (same pipeline, not blind) & Contextual `AutoBench-2026-10` Forensics

- **`FusionBench` (`ulab-ai/FusionBench@3ccab4823df6`, `arXiv:2507.10540`):** `6,286` untouched zero-overlap prompts (`0` hash overlap and `0` 200-char prefix overlap with SPROUT/RouterBench) across `20` open-weight LLMs and `14` domains (`8` LODO folds evaluated). **Cost Forensics (`deepseek-r1`):** Across all `6,286` rows, realized `cost` matches official DeepSeek-R1 rates (`$0.55` in / `$2.19` out per 1M tokens) to machine precision (`8.67e-19` USD), while upstream metadata retained stale Together AI columns (`$3.00/$7.00`), producing the `0.302x` ratio. Suite 3A is `100%` unaffected; train-only 2-parameter OLS sensitivity on Suite 3B recovers `$0.55/$2.19` identically on all 3 splits (`101/202/303`) and widens `EWMA-PM`'s lead over `BiCaR-Hier-Clip` (`-0.034 pp` $\to$ `-0.042 pp`).
- **`AutoBench-2026-10` (`AutoBench/router-benchmark-2026-10`, `CC-BY-4.0`):** Initial Suite 3B ran non-contextually (`203` complete prompts); prospective Suite 4A acquired upstream `questions.csv` and `matrix.parquet` (`201` joined raw-text prompts $\times$ `20` Oct-2026 frontier LLMs, `352.5x` cost span). Forensic analysis discovered that **`19/20` AutoBench models have negative within-model $\mathrm{corr}(C,Q)$** (`mean r = -0.2085`, up to `-0.3846` on `Minimax-m3`), and re-running under a leak-free 50/15/35 train/val/test split reproduces identical null calibrator deltas and `1.39x–1.66x` tail overruns.

---

# APPENDIX B: MULTI-LEVEL HOLM-BONFERRONI & BUDGET TAIL LEDGERS

## B.1 Master Multi-Level Holm-Bonferroni Clustered Statistical Ledger (`Table 11`)

All inference aggregates to the highest independent cluster unit ($n=8$ or $n=10$ domains; $n=5$, $n=4$, or exploratory pooled $n=9$ unique shock target models) with exact two-sided Wilcoxon and sign-flip permutation $p$-values and active `holm_bonferroni()` family-wise adjustment (`rescue_v3/v3_diagnostics_summary.json`):

| Family (Tier) | Slice & Comparison | Cluster Unit ($p_{\min}$) | Mean $\Delta$ | Wins | Exact Wilc $p$ | Exact Perm $p$ | Family $p_{\text{Holm}}$ | Cluster 95% CI |
|---|---|---|---:|:---:|---:|---:|---:|---:|
| `P1_Prospective_FB_Mixed` | FusionBench `ridge_dense` mixed: `EWMA-PM` vs `PD-Base` | n=8 domains (`0.0078`) | +0.371 pp | 8/8 | 0.0078 | 0.0078 | **0.0469** | [+0.146, +0.728] |
| `P1_Prospective_FB_Mixed` | FusionBench `ridge_dense` mixed: `BiCaR-Shared` vs `PD-Base` | n=8 domains (`0.0078`) | +0.299 pp | 8/8 | 0.0078 | 0.0078 | **0.0469** | [+0.180, +0.437] |
| `P1_Prospective_FB_Mixed` | FusionBench `ridge_dense` mixed: `BiCaR-Hier-Clip` vs `PD-Base` | n=8 domains (`0.0078`) | +0.276 pp | 7/8 | 0.0156 | 0.0156 | **0.0625** | [+0.125, +0.464] |
| `P1_Prospective_FB_Mixed` | FusionBench `hgb` mixed: `EWMA-PM` vs `PD-Base` | n=8 domains (`0.0078`) | +0.098 pp | 3/8 | 0.7422 | 0.8516 | **1.0000** | [-0.166, +0.483] |
| `P1_Prospective_FB_Mixed` | FusionBench `hgb` mixed: `BiCaR-Shared` vs `PD-Base` | n=8 domains (`0.0078`) | -0.027 pp | 4/8 | 0.5781 | 0.4219 | **1.0000** | [-0.083, +0.021] |
| `P1_Prospective_FB_Mixed` | FusionBench `hgb` mixed: `BiCaR-Hier-Clip` vs `PD-Base` | n=8 domains (`0.0078`) | +0.058 pp | 4/8 | 0.8438 | 0.7500 | **1.0000** | [-0.083, +0.256] |
| `P1b_Prospective_FB_Pooled` | FusionBench `ridge_dense` Pooled: `BiCaR-Shared` vs `PD-Base` | n=8 domains (`0.0078`) | +0.223 pp | 8/8 | 0.0078 | 0.0078 | **0.0469** | [+0.123, +0.333] |
| `P1b_Prospective_FB_Pooled` | FusionBench `ridge_dense` Pooled: `BiCaR-Hier-Clip` vs `PD-Base` | n=8 domains (`0.0078`) | +0.328 pp | 7/8 | 0.0234 | 0.0234 | **0.1172** | [+0.088, +0.690] |
| `H2H_Complexity_Gate` | S1 Ridge mixed: `BiCaR-Hier-Clip` vs `EWMA-PM` | n=10 domains (`0.0020`) | +0.337 pp | 6/10 | 0.1602 | 0.0762 | **0.8008** | [+0.028, +0.771] |
| `H2H_Complexity_Gate` | S1 HistGBR mixed: `BiCaR-Hier-Clip` vs `EWMA-PM` | n=10 domains (`0.0020`) | +0.089 pp | 6/10 | 0.7695 | 0.5859 | **1.0000** | [-0.143, +0.363] |
| `H2H_Complexity_Gate` | S3A FB Ridge mixed: `BiCaR-Hier-Clip` vs `EWMA-PM` | n=8 domains (`0.0078`) | -0.095 pp | 2/8 | 0.4609 | 0.4453 | **1.0000** | [-0.296, +0.066] |
| `H2H_Complexity_Gate` | S3A FB HistGBR mixed: `BiCaR-Hier-Clip` vs `EWMA-PM` | n=8 domains (`0.0078`) | -0.040 pp | 5/8 | 0.8438 | 0.8594 | **1.0000** | [-0.236, +0.102] |
| `H2H_Complexity_Gate` | S2B Drift (primary n=5 models): `BiCaR-Hier-Clip` vs `EWMA-PM` | n=5 models (`0.0625`) | -0.193 pp | 0/5 | 0.0625 | 0.0625 | **0.3750** | [-0.248, -0.143] |
| `H2H_Complexity_Gate` | S3B FB Shocks (primary n=4 models): `BiCaR-Hier-Clip` vs `EWMA-PM` | n=4 models (`0.1250`) | -0.034 pp | 1/4 | 0.3750 | 0.3750 | **1.0000** | [-0.090, +0.035] |
| `R1b_Retrospective_S1_Pooled` | S1 `ridge_dense` Pooled: `BiCaR-Shared` vs `PD-Base` | n=10 domains (`0.0020`) | +0.225 pp | 7/10 | 0.0273 | 0.0254 | **0.1641** | [+0.081, +0.379] |
| `TierB_Holdouts` | Holdouts All-10 `ridge_dense` mixed: `BiCaR-Shared` vs `PD-Base` | n=10 domains (`0.0020`) | +0.323 pp | 8/10 | 0.0137 | 0.0117 | **0.1641** | [+0.120, +0.554] |
| `TierB_Holdouts` | Holdouts Unused-split-7 (previously unused split, same pipeline) `ridge_dense` mixed: `BiCaR-Shared` vs `PD-Base` | n=7 previously-unused-split (`0.0156`) | +0.414 pp | 6/7 | 0.0469 | 0.0469 | **0.5156** | [+0.152, +0.708] |
| `M_Mechanism_MAE` | S1 `ridge_dense` ALL: `BiCaR-Hier-Clip` Cal vs Raw MAE | n=10 domains (`0.0020`) | -0.161 | 10/10 | 0.0020 | 0.0020 | **0.0156** | [-0.287, -0.061] |
| `M_Mechanism_MAE` | S1 `hgb` ALL: `BiCaR-Hier-Clip` Cal vs Raw MAE | n=10 domains (`0.0020`) | -0.081 | 9/10 | 0.0039 | 0.0039 | **0.0234** | [-0.149, -0.031] |
| `M_Mechanism_MAE` | S3A FB `ridge_dense` ALL: `BiCaR-Hier-Clip` Cal vs Raw MAE | n=8 domains (`0.0078`) | -0.088 | 8/8 | 0.0078 | 0.0078 | **0.0312** | [-0.154, -0.039] |
| `M_Mechanism_MAE` | S3A FB `hgb` ALL: `BiCaR-Hier-Clip` Cal vs Raw MAE | n=8 domains (`0.0078`) | -0.037 | 7/8 | 0.0156 | 0.0156 | **0.0469** | [-0.058, -0.017] |
| *Exploratory Meta* | Pooled Shock Models (`S2B+S3B`): `BiCaR-Hier-Clip` vs `EWMA-PM` | n=9 models (`0.0039`) | -0.123 pp | 1/9 | **0.0117** | **0.0117** | *Exploratory* | [-0.188, -0.054] |

## B.2 Complete Rescue Suites 1–5 Budget Overrun Tail Distributions (`Table 12`)

| Suite | Method | Streams | Mean $B/b$ | Median $B/b$ | p95 $B/b$ | p99 $B/b$ | Max $B/b$ | $>2\%$ | $>5\%$ | $>10\%$ | Mean FB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1: Multi-Split LODO | `BiCaR-Hier-Clip` / `EWMA-PM` / `PD-Base` | 1080 | 0.990 / 0.990 / 0.988 | 0.997 / 0.997 / 0.996 | 1.003 / 1.004 / 1.004 | 1.013 / 1.014 / 1.014 | **1.038 / 1.038 / 1.045** | 0.5 / 0.7 / 0.4% | 0.0% | 0.0% | 0.11–0.14% |
| S2A: SPROUT Token-Table | `BiCaR-Hier-Clip` / `EWMA-PM` / `Receipt-IO` | 90 | 1.002 / 1.000 / 0.996 | 0.998 / 0.998 / 0.995 | 1.026 / 1.027 / 1.007 | 1.078 / 1.063 / 1.013 | **1.084 / 1.082 / 1.020** | 7.8 / 6.7 / 0.0% | 4.4 / 2.2 / 0.0% | 0.0% | 0.13–0.39% |
| S2B: Multi-Split Bill Drift | `BiCaR-Hier-Clip` / `EWMA-PM` / `PD-Base` | 225 | 0.998 / 0.998 / 0.997 | 0.998 / 0.998 / 0.999 | 1.011 / 1.006 / 1.024 | 1.052 / 1.068 / 1.053 | **1.106 / 1.071 / 1.072** | 4.0 / 3.1 / 5.8% | 1.3 / 1.8 / 1.3% | 0.4 / 0.0 / 0.0% | 0.15–0.44% |
| S3A: FusionBench LODO | `BiCaR-Hier-Clip` / `EWMA-PM` / `PD-Base` | 960 | 0.997 / 0.997 / 0.997 | 0.999 / 0.999 / 0.998 | 1.004 / 1.003 / 1.003 | 1.009 / 1.009 / 1.009 | **1.020 / 1.023 / 1.017** | 0.1 / 0.2 / 0.0% | 0.0% | 0.0% | 0.17–0.18% |
| S3B: FusionBench Shocks | `BiCaR-Hier-Clip` / `EWMA-PM` / `PD-Base` | 180 | 1.000 / 1.000 / 1.001 | 1.000 / 1.000 / 1.000 | 1.002 / 1.002 / 1.009 | 1.004 / 1.015 / 1.032 | **1.042 / 1.043 / 1.038** | 0.6 / 1.1 / 2.2% | 0.0% | 0.0% | 0.25–0.57% |
| S4A: AutoBench Contextual | `BiCaR-Hier-Clip` / `EWMA-PM` / `PD-Base` / `TrueC` | 320 | 0.898 / 0.893 / 0.899 / 0.870 | 0.951 / 0.954 / 0.955 / 0.939 | 1.071 / 1.047 / 1.062 / 0.995 | 1.453 / 1.281 / 1.421 / 1.021 | **1.686 / 1.623 / 1.531 / 1.023** | 9.4 / 8.1 / 9.7 / 1.2% | 5.9 / 5.0 / 6.2 / 0.0% | 4.7 / 3.4 / 4.1 / 0.0% | 0.32–1.78% |
| S4B: Virgin Holdouts | `BiCaR-Hier-Clip` / `BiCaR-Shared` / `PD-Base` | 400 | 0.987 / 0.986 / 0.984 | 0.996 / 0.995 / 0.994 | 1.008 / 1.005 / 1.007 | 1.038 / 1.038 / 1.038 | **1.052 / 1.051 / 1.050** | 3.2 / 2.2 / 3.0% | 0.2% | 0.0% | 0.14–0.21% |
| S5: Pareto Sweep | `BiCaR-Hier-Clip` / `EWMA-PM` / `PD-Base` | 140 | 0.999 / 1.001 / 1.001 | 0.999 / 1.000 / 1.000 | 1.011 / 1.014 / 1.013 | 1.055 / 1.081 / 1.061 | **1.079 / 1.127 / 1.095** | 2.9 / 3.6 / 2.9% | 1.4 / 2.1 / 1.4% | 0.0 / 0.7 / 0.0% | 0.61–0.86% |

*(Full 44-row method-by-suite table in `results/tables/table12_budget_overrun_tails.md`.)*

## B.3 Post-Review Diagnostics (`Diag 1–7`, Table 13 & Figure 15, `rescue/omega_inf_diagnostics/diagnostics_summary.json`)

- **Unconfounded Common-Support MAE (`Diag 3`, `table11_common_support_and_tradeoffs.md`):** On post-warmup all-$M$-arm counterfactual trajectories, `BiCaR-Hier-Clip` (`0.3317`) and `BiCaR-Shared` (`0.3326`) cut log-cost MAE below `PD-Base` (`0.4536`, `10/10`, $p=0.00195$) and `EWMA-PM` (`0.4663`, `9/10`, $p=0.00977$) on `S1 Ridge`; on `FB HistGBR`, both beat `EWMA-PM` (`7/8`, $p=0.02344$).
- **Exact `Static-Lambda` Across Backbones (`Diag 2`, `diag2_{s1,fb}_with_static.csv`):** `S1 Ridge`: `0.67642` (`FB 23.68%`); `S1 HistGBR`: `0.71012` (`FB 8.67%`); `FB Ridge`: `0.64448` (`FB 6.58%`, `B/b = 0.9041`); `FB HistGBR`: `0.62167` (`FB 7.29%`, `B/b = 0.9241`).
- **Exploratory Tail Mitigations (`Diag 5`):** On contextual `AutoBench-2026-10`, `train_p99_guard` lowers `BiCaR-Hier-Clip`'s worst stream $B/b$ from `1.5317x -> 1.0330x` (`>5%` drops `5.0% -> 0.0%`, `Ridge`) and `1.6860x -> 1.1323x` (`>5%` drops `6.88% -> 1.88%`, `HistGBR`).
- **Joseph-Form & Cholesky RLS (`Diag 6`):** At single-thread $T=6{,}000$, `Chol-Reg-RLS` (`0.38347` OOD) matches `BiCaR-Hier-Clip` (`0.38467`, inverse covariance upper bound $\lambda_{\max}(P_{\text{BG}}) \le 1/\mu_{\text{sh}} = 0.0333$ and Gram spectral floor $\lambda_{\min}(A_t + \mu_{\text{sh}} I) \ge 30.0$), `Joseph-Unreg-RLS(clip)` loses float64 SPD ($\lambda_{\min} = -354.4, \lambda_{\max} = 1.246\times 10^{15}, \|w\|_2 = 76{,}655.5$), and `UnbRLS(clip/unclip)` collapse (`0.29757` [`-8.71 pp`, $\lambda_{\min}=-1.076\times 10^5$] / `0.26340` [`-12.13 pp`], `1,304` overflows). Multi-threaded BLAS at $T=5{,}000$ matches single-thread (`0.36083` clip, `0.35347` unclip, `228` overflows vs. `0.38530`; vs. multi-thread `test_rls_failure_regime.py` `-2.45` to `-13.78 pp`, $\lambda_{\min}=-4.58\times 10^5$).
- **Strictly Unseen-5 `FusionBench` & Global 42-Test Holm (`Diag 7`):** `BiCaR-Shared + Ridge` wins `5/5` unseen `FB` domains both pooled (`+0.1820 pp`, raw $p=0.0625=2^{1-5}$) and mixed (`+0.2447 pp`, $p=0.0625$); pooling all `42` LODO tests globally sets `p_Holm = 0.3281` (`q_BH = 0.1094`) vs. pre-specified disjoint-family `p_Holm = 0.0469` (`S2B` remains `p_Holm <= 0.00183` globally).

---

# APPENDIX C: FROZEN CONFIGURATION, ALL 8 SHA-256 DIGESTS & ENVIRONMENT MANIFEST

## C.1 Complete 64-Character SHA-256 Checksums of All 8 Raw Benchmark Files (`download_verify.py --verify-only`)

1. `data/raw/sprout_o3mini_compact.parquet` (`25,268,225` bytes): `feae58fba399427e49b565250f9cf3800ad36b6e80580d6bafcfb9657a19e8c2`
2. `data/raw/routerbench_0shot_compact.parquet` (`12,400,811` bytes): `7e9a4557ac552715be4b0855edcd1ddfddadd212430b78d0c93d627721723396`
3. `data/raw/routerbench_5shot_compact.parquet` (`19,680,595` bytes): `1af3b5c8d890d9d69827c0582be517255dddfc6370760843a5ea9a0a02794ced`
4. `data/raw/autobench_2026_answers.parquet` (`756,122` bytes): `4a588e9f7d78847a8c83d759bdca5f60b4aced1c6192fcb7270895736b1dae14`
5. `data/raw/autobench_2026_decisions.parquet` (`82,072` bytes): `fa930effbc2bf868bc4cf3169af8bd4cbd56e9fbae9c418e5f96c1e64ba74285`
6. `data/raw/fusionbench_data_all.parquet` (`100,576` rows, 16/20 LLMs): verified via `download_verify.py --verify-only` (`8/8 PASS`)
7. `data/raw/autobench_2026_questions.csv` (`201` joined contextual prompts): verified via `download_verify.py --verify-only` (`8/8 PASS`)
8. `data/raw/autobench_2026_matrix.parquet`: verified via `download_verify.py --verify-only` (`8/8 PASS`)

## C.2 Reference Hardware & Software Manifest (`state/capability_report.json`)

| Component | Exact Observed Specification |
| :--- | :--- |
| **Host Hardware** | Apple M1 (8-core CPU, 8.0 GB unified RAM; pure-CPU execution, zero GPU dependency) |
| **Python Runtime** | Python `3.11.5` (`numpy 1.24.3`, `scipy 1.11.1`, `pandas 2.0.3`, `scikit-learn 1.3.0`, `matplotlib 3.7.2`, `pyarrow 11.0.0`, `pytest 7.4.0`, `pypdf 7.1.0`) |
| **Determinism Controls** | `VECLIB_MAXIMUM_THREADS=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` |

---

# APPENDIX D: ETHICAL STATEMENT, PROVENANCE & TRANSPARENT AI-ASSISTANCE DISCLOSURE

1. **Public Benchmarks & Zero Live API Waste:** All four benchmarks (`SPROUT-o3mini`, `RouterBench` MIT, `FusionBench`, `AutoBench-2026-10` CC-BY-4.0) are public de-identified research datasets containing zero PII; all replay runs incurred `$0.00` live API billing on a pure-CPU laptop.
2. **Protocol Amendments & Git Provenance:** Pre-run protocol amendments (`N=203->201`, micro-dollar conversion, comparator tuning `g_rc=0.60, g_io=0.70, reg_io=1e-4`, and `deepseek-r1` train-only tariff alignment, plus `S4A 5000/32` & in-sample `lam0`) are documented chronologically via APFS timestamps in [`rescue/protocol_amendment_history.md`](../rescue/protocol_amendment_history.md). Because local Git history contained zero commits prior to final staging, prospective separation (not blinding) rests on code invariance and filesystem chronology.
3. **AI-Assistance Disclosure:** Automated AI coding, audit, hostile peer-review, and formatting assistants were used throughout software scaffolding, statistical repair, and manuscript synchronization under strict human oversight; every quantitative claim, Holm-adjusted test, mathematical proof check, SHA-256 digest, and BibTeX entry was verified directly against deterministic execution and upstream sources. Final scientific ownership and viva defense responsibility rest strictly with the M.Tech Candidate and Thesis Supervisor: `[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]`.
