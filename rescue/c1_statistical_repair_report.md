# Critical Issue C1 & Section 09 Statistical Repair Report

**Investigator:** Specialist Agent R01 (Statistical Error & Dependency Structure Investigator)  
**Audit Scope:** Critical Issue C1 (Pseudoreplication, Dependency Structure, Clustered Non-Parametric Inference) & Section 09 (Budget Fairness & Spend-Confounding Audit)  
**Machine-Readable Audit Data:** [`rescue/c1_statistical_audit.json`](./c1_statistical_audit.json)  
**Audited Inputs (Read-Only):** `results/metrics/main_suite{1,2,3,4}_*.csv`, `results/metrics/statistical_tests.json`, `results/metrics/ablations_robustness.json`, `experiments/scripts/run_main_experiments.py`, `src/routing/policies.py`, `src/data/loaders.py`

---

## Executive Verdict: What Survives vs. What Must Be Retracted or Downgraded

Exact bit-for-bit verification reproduces `results/metrics/statistical_tests.json` with $\max|\Delta| = 0.00 \times 10^0$ on both mean differences and Wilcoxon $p$-values. That exact reproduction confirms that **every headline $p$-value in the current manuscript treats dependent stream runs ($n = 450$, $n = 280$, $n = 150$, $n = 90$) as independent observations**, despite severe multi-level nesting (single `split_seed=101` folds, shared frozen predictors, 100% identical prompt sequences reused across budgets and burst schedules, finite-pool resampling up to $14.1\times$ on LODO and $98.0\times$ on AutoBench, and identical base streams shared across all target models and shock multipliers in Suite 3). Across LODO domains, the intraclass correlation ($\text{ICC}_1 = 0.146\text{–}0.239$) inflates the true cluster standard error by **$2.9\times\text{–}4.0\times$** (design effect $\text{DEFF} = 7.9\text{–}15.6$); across Suite 3 price shocks, $\text{DEFF} = 4.0\text{–}5.0$ inflates the SE by **$2.0\times\text{–}2.2\times$**.

| Claim ID | Current Manuscript Claim | Clustered Verdict | Repaired, Zero-Spin Evidence |
| --- | --- | --- | --- |
| **CLM-01** | *"BiCaR-Hier delivers Holm-significant gains across all three pacer families on SPROUT LODO ($+0.12$ to $+0.17\text{ pp}$, $p_{\text{Holm}} \le 0.0206$)."* | **RETRACT** | Pooled across schedules, `BiCaR-Hier` fails significance on SPROUT ($n=5$: $3/5$ domains win for PD/EMA/PW, exact Wilcoxon $p = 0.4375 / 0.6250 / 0.4375$) and across all $n=10$ LODO domains (PD $+0.136\text{ pp}$, $6/10$, $p = 0.3223$, boot 95% CI $[-0.056, +0.343]\text{ pp}$; EMA $+0.057\text{ pp}$, $4/10$, $p = 1.000$; PW $+0.100\text{ pp}$, $6/10$, $p = 0.5566$). **However, `BiCaR-Shared+PD` DOES survive pooled LODO ($n=10$: $+0.195\text{ pp}$, $9/10$, exact Wilcoxon $p = 0.0098$, sign $p = 0.0215$, boot CI $[+0.086, +0.309]\text{ pp}$).** |
| **CLM-02** | *"Interleaved `mixed_uniform` wins decisively across all three pacers (RouterBench $n=150$: PD $+0.46\text{ pp}$ $p=2.04\times 10^{-8}$, EMA $+0.20\text{ pp}$, PW $+0.33\text{ pp}$)."* | **SURVIVES WITH QUALIFICATION** | Across all $n=10$ LODO domains on `mixed_uniform`, **`BiCaR-Hier+PD` IS domain-level significant (unadjusted)**: $+0.317\text{ pp}$ (median $+0.283\text{ pp}$, $8/10$ wins, exact Wilcoxon $p = 0.0371$, exact permutation $p = 0.0293$, cluster boot 95% CI $[+0.087, +0.579]\text{ pp}$; 3-pacer $p_{\text{Holm}}=0.1113$). `Pathwise` ($+0.214\text{ pp}$, $8/10$, $p = 0.0645$, CI $[+0.033, +0.414]$) and `EMA` ($+0.220\text{ pp}$, $6/10$, $p = 0.0840$, CI $[+0.011, +0.436]$) are directionally positive with CIs $>0$ but miss exact Wilcoxon $p<0.05$. **`BiCaR-Shared+PD` is unanimous $10/10$ on `mixed_uniform` ($+0.377\text{ pp}$, exact Wilcoxon/sign/perm $p = 0.00195$, CI $[+0.160, +0.677]\text{ pp}$).** Both burst schedules are null ($p = 1.000$ front, $p = 0.7695$ mid). |
| **CLM-03** | *"Holm-significant RouterBench ID-slice starvation recovery ($+0.31\text{ pp}$, $p_{\text{Holm}} = 0.0090$; `mixed_uniform` $+0.96\text{ pp}$, $p = 1.12\times 10^{-7}$)."* | **RETRACT $p$-VALUE; DOWNGRADE TO CONDITIONAL** | Not domain-level significant on RouterBench ($n=5$: only **$2/5$ domains win**—MBPP $+1.274\text{ pp}$, GSM8K $+0.509\text{ pp}$—exact Wilcoxon $p = 0.8125$, boot CI $[-0.089, +0.840]\text{ pp}$) nor across $n=10$ pooled ($+0.204\text{ pp}$, $6/10$, $p = 0.1309$) or `mixed_uniform` ($+0.556\text{ pp}$, $6/10$, $p = 0.1934$). Consistent with Theorem 2a vs. Corollary 1, ID recovery applies only to $\rho > 1$ cost-underestimation domains, not universally across domains. |
| **CLM-04** | *"BiCaR cuts post-warmup on-policy log-cost MAE across domains."* | **SURVIVES STRONGLY** | Unanimous **$10/10$ domains** improved across every variant (`BiCaR-Hier+PD`: $-0.1354$ / $-31.5\%$, exact Wilcoxon/sign/perm $p = 0.00195$, boot CI $[-0.2412, -0.0512]$; identical $10/10$, $p = 0.00195$ for `Shared+PD`, `Hier+EMA`, `Hier+Pathwise`, and on every schedule). |
| **CLM-05** | *"Suite 3 mid-stream $3\times$/$5\times$ API price shocks deliver $p_{\text{Holm}} \le 5.05\times 10^{-9}$ across all three pacers and $p_{\text{Holm}} \le 0.0044$ per benchmark."* | **SURVIVES AT MODEL LEVEL ($n=7$); RETRACT STREAM & PER-BENCHMARK $p$-VALUES** | Aggregated to unique target models ($n=7$, collapsing nested $3\times$/$5\times$, budgets, and shared base streams), `BiCaR-Hier` achieves **unanimous $7/7$ wins** and exact Wilcoxon/sign/perm **$p = 0.015625$** (3-pacer $p_{\text{Holm},3} = 0.046875$) for **overall quality across all three pacers** (PD $+0.467\text{ pp}$, EMA $+0.384\text{ pp}$, PW $+0.534\text{ pp}$) and **$7/7$ ($p = 0.015625$)** for PD ($+0.577\text{ pp}$) and PW ($+0.632\text{ pp}$) post-shock. **Downgrade EMA post-shock** ($5/7$, $p = 0.0781$, NS). Contextual-only ($n=5$) is $5/5$ ($+0.588\text{ pp}$ overall, $+0.764\text{ pp}$ post-shock) at the mathematical two-sided floor $p = 0.0625$; dataset-level ($n=3$) is $3/3$ at floor $p = 0.25$. Must disclose within-dataset single-fold / identical base-stream sharing across the 7 models. |
| **CLM-06** | *"H4a: `BiCaR-Hier` decisively beats `BiCaR-Shared` on price shocks ($+0.52\text{ pp}$, $p = 1.41\times 10^{-13}$)."* | **DOWNGRADE $p$-VALUE; PRESERVE EFFECT** | Retract stream $p = 1.41\times 10^{-13}$. Significant at cell level ($n=14$: $+0.360\text{ pp}$, $11/14$, $p = 0.0107$; contextual $n=10$: $+0.525\text{ pp}$, $10/10$, $p = 0.00195$). At model level ($n=7$), $6/7$ win with marginal exact Wilcoxon $p = 0.0781$ (boot CI $[+0.105, +0.620]\text{ pp}$); contextual $n=5$ is $5/5$ ($+0.525\text{ pp}$ overall, $+0.737\text{ pp}$ post-shock) at exact floor $p = 0.0625$. Meanwhile `BiCaR-Shared+PD` fails vs. `PD-Base` ($n=7$: $p = 0.1562$ overall, $p = 0.5781$ post-shock). |
| **CLM-07** | *"H1: `Static-Lambda` collapses and `TrueC-PD > PD-Base` across all suites."* | **SURVIVES ON LODO; QUALIFY ON SUITE 3** | LODO ($n=10$): `BiCaR-Hier+PD > Static` ($+7.032\text{ pp}$, $10/10$, $p = 0.00195$) and `TrueC-PD > PD-Base` ($+0.929\text{ pp}$, $10/10$, $p = 0.00195$). Suite 3 ($n=7$): `TrueC-PD > PD-Base` drops to $5/7$ ($p = 0.0781$) because `TrueC-PD` loses on both constant-prior AutoBench models ($5/5$ on contextual models, $+1.468\text{ pp}$, $p = 0.0625$ floor; $10/10$ contextual cells, $p = 0.00195$). |
| **CLM-08** | *"H5: Across all 10 LODO domains, MAE reduction strongly governs accuracy gain ($r = 0.874$, $\rho = 0.939$, $p < 10^{-3}$)."* | **SCOPE-RESTRICT TO `mixed_uniform`** | The $r = 0.874$ / $\rho = 0.939$ statistic was computed **solely on the `mixed_uniform` $b_{\mathrm{frac}}=0.20$ diagnostic slice** (strengthening on all-budget `mixed_uniform`: $r = 0.893$, $p = 0.00050$, $\rho = 0.952$, $p = 2.28\times 10^{-5}$, LOO $\rho \in [0.933, 0.983]$). Pooled across all three schedules, the 10-domain correlation **collapses to $r = 0.043$ ($p = 0.907$), $\rho = 0.358$ ($p = 0.310$)**, and turns negative in Pearson on bursts ($r = -0.239$ front, $r = -0.349$ mid). |
| **CLM-09** | *"Section 09: Budget fairness—no spend confounding; SPROUT/RB max $B/b = 1.063$."* | **NO SPEND CONFOUNDING; RETRACT MAX-CAP CLAIM** | Gains are **NOT driven by over-spending**: Spearman($\Delta B/b, \Delta Q$) is negative on S1 ($-0.058$, $p=0.22$), negative on LODO `mixed_uniform` ($-0.111$, $p=0.055$), and significantly negative on S3 ($-0.170$, $p=0.0043$; contextual $-0.173$, $p=0.0142$), with larger gains when BiCaR spends $\le$ PD-Base. **However, the "max $1.063$" claim is factually false**: `BiCaR-Hier+Pathwise` hits **$1.0782$** on S1 SPROUT, and S3 SPROUT hits **$1.0713$** (`BiCaR-Hier+PD`) and **$1.1418$–$1.1550$** (`Pathwise`). S3 tail violations ($>1\%$ / $>5\%$) are non-trivial on SPROUT (`BiCaR-Hier+PD`: $11.7\%$ / $3.3\%$) and severe on AutoBench ($22.5\%$ / $12.5\%$, max $1.1956$). |

---

## 1. Exact Dependency Hierarchy Reconstruction (Suites 1–4)

Inspecting `experiments/scripts/run_main_experiments.py` and `src/routing/policies.py` directly reveals dependency layers **even deeper than simple seed nesting**:

### 1.1 Suites 1 & 2 — LODO (`900` streams = `450` SPROUT-o3mini + `450` RouterBench-0shot)

```
2 Datasets (SPROUT-o3mini, RouterBench-0shot)
 └─ 5 LODO Domains per dataset (n = 10 domains total)
     [NOTE: Within each dataset, the 5 folds overlap heavily: mean cross-fold id_train Jaccard = 0.354 (SPROUT) and 0.358 (RB);
      every held-out OOD domain sits inside the other 4 folds' ID pools.]
     └─ 1 LODO Split per domain (split_seed = 101; 1 frozen PromptFeaturizer & ExAnteRoutingPredictors)
         └─ 3 Budgets (budget_frac ∈ {0.10, 0.20, 0.35})
             [CODE-VERIFIED EXACT REUSE: make_stream_with_ctx(..., seed=seed) ignores budget_frac!
              All 3 budgets execute on the 100% IDENTICAL 1,500-prompt stream sequence per (domain, schedule, seed).]
             └─ 3 Schedules (mixed_uniform, ood_front_burst, ood_mid_burst)
                 [CODE-VERIFIED EXACT REUSE: build_stream() consumes NO RNG calls before drawing id_draw/ood_draw
                  for ood_front_burst and ood_mid_burst -> 100% IDENTICAL prompt multiset and sequence across both bursts.]
                 └─ 10 Stream Seeds (seed ∈ {0..9}, T = 1500, 900 ID + 600 OOD)
                     [Drawn from ONE shared finite id_test pool and ONE shared finite ood_test pool.]
```

**Exact Finite Test Pool Sizes, Resampling Factors, and Cross-Seed Prompt Overlap (`split_seed=101`):**

| Benchmark: Domain | $n_{\text{id,test}}$ | $n_{\text{ood,test}}$ | OOD Replacement? | OOD Resamp. (1 Stream / 10 Seeds / 90 Streams) | Mean Pairwise Seed Jaccard (OOD / ID) | Budgets Identical Stream? | Front=Mid Burst Multiset? |
| --- | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| `SP: RAGBench` | 8,270 | 1,662 | No | 0.36× / 3.6× / 32.5× | 0.223 / 0.056 | **Yes (100%)** | **Yes (100%)** |
| `SP: MMLU-Pro` | 6,254 | 11,745 | No | 0.05× / 0.5× / 4.6× | 0.026 / 0.077 | **Yes (100%)** | **Yes (100%)** |
| `SP: GPQA` | 8,507 | **476** | **Yes** | **1.26× / 12.6× / 113.4×** | **0.564** / 0.055 | **Yes (100%)** | **Yes (100%)** |
| `SP: MuSR` | 8,457 | **730** | No | **0.82× / 8.2× / 74.0×** | **0.697** / 0.056 | **Yes (100%)** | **Yes (100%)** |
| `SP: MATH` | 6,672 | 9,651 | No | 0.06× / 0.6× / 5.6× | 0.033 / 0.073 | **Yes (100%)** | **Yes (100%)** |
| `RB: MBPP` | 7,211 | **425** | **Yes** | **1.41× / 14.1× / 127.1×** | **0.610** / 0.066 | **Yes (100%)** | **Yes (100%)** |
| `RB: Chinese-Eval` | 7,140 | **782** | No | **0.77× / 7.7× / 69.1×** | **0.621** / 0.067 | **Yes (100%)** | **Yes (100%)** |
| `RB: GSM8K` | 5,806 | 7,450 | No | 0.08× / 0.8× / 7.2× | 0.043 / 0.084 | **Yes (100%)** | **Yes (100%)** |
| `RB: Enterprise-NLP` | 7,111 | **925** | No | **0.65× / 6.5× / 58.4×** | **0.479** / 0.067 | **Yes (100%)** | **Yes (100%)** |
| `RB: MMLU` | 4,489 | 14,037 | No | 0.04× / 0.4× / 3.8× | 0.023 / 0.111 | **Yes (100%)** | **Yes (100%)** |

### 1.2 Suite 3 — Mid-Stream API Price Shocks (`280` streams)

```
3 Benchmarks (SPROUT-o3mini [120], RouterBench-0shot [80], AutoBench-2026-10 [80])
 ├─ SPROUT-o3mini: ALL 120 streams come from ONE SINGLE FOLD (sp_folds["RAGBench"], split_seed=101, id_test=8,270, T=1500)
 │   └─ 3 Target Models (openai-gpt-4o-mini, wxai-llama-3-3-70b-instruct, openai-o3-mini)
 │       └─ 2 Nested Multipliers (3x, 5x) -> 6 cells
 │           └─ 2 Budgets (0.12, 0.25) -> 12 cells x 10 seeds (seed+300)
 │               [CODE-VERIFIED: seed+300 does NOT vary with model, mult, or budget!
 │                All 12 combinations per seed share the EXACT SAME 1,500-prompt base stream.]
 ├─ RouterBench-0shot: ALL 80 streams come from ONE SINGLE FOLD (rb_folds["MBPP"], split_seed=101, id_test=7,211, T=1500)
 │   └─ 2 Target Models (zero-one-ai/Yi-34B-Chat, gpt-3.5-turbo-1106)
 │       └─ 2 Nested Multipliers (3x, 5x) -> 4 cells
 │           └─ 2 Budgets (0.12, 0.25) -> 8 cells x 10 seeds (seed+300; EXACT SAME base stream across all 8 cells/seed)
 └─ AutoBench-2026-10: ONE 50/50 split (seed=101) of 203 prompts -> n_test = 102 prompts resampled 9.80x/stream (98.0x/10 seeds)
     [Non-contextual: raw prompt text omitted, X_ctx = 0, constant-prior predictors]
     └─ 2 Target Models (Deepseek-v4-flash-0731, Gpt-5.6-luna)
         └─ 2 Nested Multipliers (3x, 5x) -> 4 cells
             └─ 2 Budgets (0.04, 0.10) -> 8 cells x 10 seeds (seed+700; EXACT SAME base stream across all 8 cells/seed)
```

**Empirical Nesting Evidence:** Across the `n = 140` matched `(model, budget, seed)` pairs, the stream-level Spearman correlation between `3x` and `5x` quality gains is $\rho = 0.389$ ($p = 2.10 \times 10^{-6}$); across the `n = 7` models, the model-mean `3x` vs. `5x` Pearson correlation is $r = 0.430$ (overall) and $r = 0.411$ (post-shock). Thus **the 14 `(dataset × model × mult)` cells are NOT independent**—they are strictly nested inside `n = 7` target models, which themselves are nested inside `n = 3` single-fold benchmarks (only `n = 5` contextual models in `n = 2` contextual benchmarks).

### 1.3 Suite 4 — Controls (`180` streams)
- **4A (`RouterBench-0to5shot`, 120 streams):** Single split (`seed=101`) of `26,802` aligned pairs (`n_test = 5,361`). Same RNG seed (`seed + 900`) is reused across both `PromptVisible` (60 streams) and `WrapperHidden` (60 streams), across all 3 budgets (`0.15, 0.30, 0.50`), and across 2 schedules (`mixed_uniform`, `ood_mid_burst`).
- **4B (`Pure_ID_Control`, 60 streams):** Single fold per dataset (`sp_folds["RAGBench"]` and `rb_folds["MBPP"]`, `split_seed=101`); exact same stream (`seed + 1100`) reused across all 3 budgets (`0.15, 0.30, 0.50`).

### 1.4 Empirical Variance Decomposition, ICC, and Effective Sample Size (`BiCaR-Hier+PD - PD-Base`)

| Suite & Clustering Level | Total Streams $N$ | Clusters $k$ | $\text{ICC}_1$ | Between-Cluster $R^2$ | Kish $\text{DEFF}$ | $n_{\text{eff}}$ | Naive Stream SE | Cluster-Mean SE | SE Inflation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LODO Pooled by Domain | 900 | 10 | 0.146 | 0.142 | **14.0** | 64.4 | 0.00029 | 0.00107 | **3.7×** |
| SPROUT LODO by Domain | 450 | 5 | 0.155 | 0.136 | **14.8** | 30.5 | 0.00036 | 0.00140 | **3.9×** |
| RouterBench LODO by Domain | 450 | 5 | 0.164 | 0.144 | **15.6** | 28.8 | 0.00044 | 0.00178 | **4.0×** |
| LODO `mixed_uniform` by Domain | 300 | 10 | 0.239 | 0.244 | **7.9** | 37.9 | 0.00047 | 0.00135 | **2.9×** |
| Suite 3 Overall by Cell (Model×Mult) | 280 | 14 | 0.209 | 0.235 | **5.0** | 56.3 | 0.00057 | 0.00128 | **2.2×** |
| Suite 3 Overall by Target Model | 280 | 7 | 0.078 | 0.088 | **4.0** | 69.2 | 0.00057 | 0.00116 | **2.0×** |
| Suite 3 Post-Shock by Target Model | 280 | 7 | 0.096 | 0.104 | **4.8** | 58.9 | 0.00080 | 0.00175 | **2.2×** |

### 1.5 Exact Mathematical Power Floors for Small-Cluster Non-Parametric Tests
For any two-sided exact Wilcoxon signed-rank, exact binomial sign, or exact paired sign-flip permutation test on $n$ clusters, the **minimum attainable $p$-value** (even with $n/n$ unanimous wins) is $p_{\min}(n) = 2 / 2^n = 2^{-(n-1)}$:
- $n = 14$: $p_{\min} = 1/8192 = 0.000122$
- $n = 10$: $p_{\min} = 1/512 = 0.001953$
- $n = 7$: $p_{\min} = 1/64 = 0.015625$ (survives $\alpha=0.05$ unadjusted and 3-pacer Holm $3 \times 0.015625 = 0.046875$, but **cannot** survive an omnibus 12-test Holm penalty)
- $n = 5$: **$p_{\min} = 1/16 = 0.0625 > 0.05$** — mathematically impossible to attain two-sided $p < 0.05$ even with $5/5$ unanimous wins (single-benchmark SPROUT/RB LODO and contextual-only Suite 3 models!)
- $n = 3$: **$p_{\min} = 1/4 = 0.2500 > 0.05$** — mathematically impossible at dataset level!

---

## 2. Recomputed Clustered Non-Parametric Inference — Suites 1 & 2 (LODO)

All CIs use $B = 20{,}000$ cluster-level percentile bootstrap resamples (`seed=42`). Quality deltas are reported in raw probability units (multiply by $100$ for percentage points, pp). Negative `log_cost_mae` diff (`cal_A - raw_B`) indicates MAE reduction (improvement).

### 2.1 Domain-Level LODO Pooled Across All 3 Schedules ($n = 10$ Domains)

| Comparison | Metric | Mean $\Delta$ | Median $\Delta$ | [Min, Max] | Wins ($n=10$) | Exact Wilcoxon $p$ | Exact Sign $p$ | Exact Perm $p$ | Cluster Boot 95% CI | Naive Stream $p$ ($n=900$) |
| --- | --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **BiCaR-Hier+PD vs PD-Base** | `mean_quality` | +0.00136 | +0.00083 | [-0.00293, +0.00750] | 6/10 | **0.3223** | 0.7539 | 0.2422 | [-0.00056, +0.00343] | $8.77\times 10^{-8}$ |
| **BiCaR-Shared+PD vs PD-Base** | `mean_quality` | **+0.00195** | +0.00218 | [-0.00115, +0.00557] | **9/10** | **0.0098** | **0.0215** | **0.0098** | **[+0.00086, +0.00309]** | $3.03\times 10^{-16}$ |
| **BiCaR-Hier+EMA vs EMA-Pacer** | `mean_quality` | +0.00057 | -0.00062 | [-0.00852, +0.01000] | 4/10 | **1.0000** | 0.7539 | 0.7344 | [-0.00240, +0.00371] | 0.0480 |
| **BiCaR-Hier+PW vs PW-Pacer** | `mean_quality` | +0.00100 | +0.00041 | [-0.00460, +0.00798] | 6/10 | **0.5566** | 0.7539 | 0.4023 | [-0.00099, +0.00317] | $1.10\times 10^{-5}$ |
| **TrueC-PD vs PD-Base (H1)** | `mean_quality` | **+0.00929** | +0.00753 | [+0.00076, +0.02304] | **10/10** | **0.0020** | **0.0020** | **0.0020** | **[+0.00464, +0.01420]** | $<10^{-70}$ |
| **BiCaR-Hier+PD vs Static (H1)** | `mean_quality` | **+0.07032** | +0.06941 | [+0.00140, +0.23401] | **10/10** | **0.0020** | **0.0020** | **0.0020** | **[+0.03387, +0.11447]** | $<10^{-70}$ |
| **BiCaR-Hier+PD vs PD-Base** | `id_quality` | +0.00204 | +0.00101 | [-0.00130, +0.01274] | 6/10 | **0.1309** | 0.7539 | 0.1133 | [+0.00007, +0.00476] | $1.31\times 10^{-4}$ |
| **BiCaR-Shared+PD vs PD-Base** | `id_quality` | +0.00243 | +0.00150 | [-0.00262, +0.01334] | 7/10 | **0.1309** | 0.3438 | 0.0742 | [+0.00026, +0.00529] | $4.57\times 10^{-9}$ |
| **BiCaR-Hier+EMA vs EMA-Pacer** | `id_quality` | +0.00135 | +0.00025 | [-0.00096, +0.00919] | 5/10 | **0.4922** | 1.0000 | 0.2734 | [-0.00020, +0.00343] | 0.0894 |
| **BiCaR-Hier+PW vs PW-Pacer** | `id_quality` | +0.00170 | +0.00058 | [-0.00205, +0.01134] | 7/10 | **0.0840** | 0.3438 | 0.1289 | [-0.00004, +0.00413] | $4.73\times 10^{-4}$ |
| **BiCaR-Hier+PD vs PD-Base** | `log_cost_mae` | **-0.13541** (-31.5%) | -0.06821 | [-0.53286, -0.00792] | **10/10** (lower) | **0.0020** | **0.0020** | **0.0020** | **[-0.24115, -0.05118]** | $<10^{-100}$ |
| **BiCaR-Shared+PD vs PD-Base** | `log_cost_mae` | **-0.12828** (-29.8%) | -0.06203 | [-0.53211, -0.00794] | **10/10** (lower) | **0.0020** | **0.0020** | **0.0020** | **[-0.23364, -0.04627]** | $<10^{-100}$ |
| **BiCaR-Hier+EMA vs EMA-Pacer** | `log_cost_mae` | **-0.13679** (-31.5%) | -0.06849 | [-0.53179, -0.01054] | **10/10** (lower) | **0.0020** | **0.0020** | **0.0020** | **[-0.24135, -0.05329]** | $<10^{-100}$ |
| **BiCaR-Hier+PW vs PW-Pacer** | `log_cost_mae` | **-0.13638** (-31.6%) | -0.07021 | [-0.53243, -0.00988] | **10/10** (lower) | **0.0020** | **0.0020** | **0.0020** | **[-0.24175, -0.05243]** | $<10^{-100}$ |

**Single-Benchmark Domain-Level Breakdown ($n = 5$ each; note $p_{\min}(5) = 0.0625$):**
- **SPROUT-o3mini ($n=5$, pooled):** `BiCaR-Hier+PD` $+0.171\text{ pp}$ ($3/5$, $p=0.4375$, CI $[-0.073, +0.408]\text{ pp}$); `BiCaR-Hier+EMA` $+0.124\text{ pp}$ ($3/5$, $p=0.6250$); `BiCaR-Hier+Pathwise` $+0.143\text{ pp}$ ($3/5$, $p=0.4375$); **`BiCaR-Shared+PD` $+0.223\text{ pp}$ ($5/5$, $p=0.0625$ floor, CI $[+0.117, +0.304]\text{ pp}$)**.
- **RouterBench-0shot ($n=5$, pooled):** `BiCaR-Hier+PD` $+0.101\text{ pp}$ ($3/5$, $p=0.8125$); ID-Q $+0.310\text{ pp}$ (**$2/5$ wins only**, $p=0.8125$, CI $[-0.089, +0.840]\text{ pp}$); `BiCaR-Hier+EMA` $-0.010\text{ pp}$ ($1/5$, $p=0.6250$); `BiCaR-Hier+Pathwise` $+0.057\text{ pp}$ ($3/5$, $p=1.0000$); `BiCaR-Shared+PD` $+0.167\text{ pp}$ ($4/5$, $p=0.1875$).

### 2.2 Domain-Level LODO Stratified by Arrival Schedule ($n = 10$ Domains)

This stratification provides the sharpest empirical validation of Theorem 1b's i.i.d.-mixing assumption—and reveals the decisive gap between `mixed_uniform` and contiguous bursts:

| Comparison | Schedule | Metric | Mean $\Delta$ | Median $\Delta$ | Wins ($n=10$) | Exact Wilcoxon $p$ | Exact Sign $p$ | Exact Perm $p$ | Cluster Boot 95% CI |
| --- | --- | --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **BiCaR-Hier+PD vs PD-Base** | **`mixed_uniform`** | `mean_quality` | **+0.00317** | **+0.00283** | **8/10** | **0.0371** | 0.1094 | **0.0293** | **[+0.00087, +0.00579]** |
| BiCaR-Hier+PD vs PD-Base | `ood_front_burst` | `mean_quality` | +0.00043 | -0.00049 | 4/10 | 1.0000 | 0.7539 | 0.7910 | [-0.00270, +0.00354] |
| BiCaR-Hier+PD vs PD-Base | `ood_mid_burst` | `mean_quality` | +0.00047 | +0.00024 | 5/10 | 0.7695 | 1.0000 | 0.7949 | [-0.00293, +0.00359] |
| **BiCaR-Shared+PD vs PD-Base** | **`mixed_uniform`** | `mean_quality` | **+0.00377** | **+0.00217** | **10/10** | **0.0020** | **0.0020** | **0.0020** | **[+0.00160, +0.00677]** |
| BiCaR-Shared+PD vs PD-Base | `ood_front_burst` | `mean_quality` | +0.00115 | +0.00177 | 9/10 | 0.0840 | **0.0215** | 0.4160 | [-0.00162, +0.00341] |
| BiCaR-Shared+PD vs PD-Base | `ood_mid_burst` | `mean_quality` | +0.00093 | +0.00191 | 7/10 | 0.3223 | 0.3438 | 0.5371 | [-0.00197, +0.00338] |
| **BiCaR-Hier+EMA vs EMA-Pacer** | **`mixed_uniform`** | `mean_quality` | +0.00220 | +0.00245 | 6/10 | 0.0840 | 0.7539 | 0.0879 | **[+0.00011, +0.00436]** |
| BiCaR-Hier+EMA vs EMA-Pacer | `ood_front_burst` | `mean_quality` | -0.00023 | -0.00036 | 4/10 | 0.6250 | 0.7539 | 0.9258 | [-0.00476, +0.00424] |
| BiCaR-Hier+EMA vs EMA-Pacer | `ood_mid_burst` | `mean_quality` | -0.00026 | -0.00021 | 5/10 | 1.0000 | 1.0000 | 0.9102 | [-0.00437, +0.00355] |
| **BiCaR-Hier+PW vs PW-Pacer** | **`mixed_uniform`** | `mean_quality` | +0.00214 | +0.00160 | 8/10 | 0.0645 | 0.1094 | 0.0605 | **[+0.00033, +0.00414]** |
| BiCaR-Hier+PW vs PW-Pacer | `ood_front_burst` | `mean_quality` | +0.00063 | -0.00008 | 5/10 | 0.9219 | 1.0000 | 0.7461 | [-0.00302, +0.00422] |
| BiCaR-Hier+PW vs PW-Pacer | `ood_mid_burst` | `mean_quality` | +0.00023 | +0.00013 | 6/10 | 0.7695 | 0.7539 | 0.8379 | [-0.00299, +0.00323] |
| **BiCaR-Hier+PD vs PD-Base** | **`mixed_uniform`** | `id_quality` | +0.00556 | +0.00104 | 6/10 | 0.1934 | 0.7539 | 0.1367 | [+0.00000, +0.01350] |
| **BiCaR-Shared+PD vs PD-Base** | **`mixed_uniform`** | `id_quality` | +0.00602 | +0.00217 | 8/10 | 0.1309 | 0.1094 | 0.1113 | **[+0.00022, +0.01429]** |
| **TrueC-PD vs PD-Base** | **`mixed_uniform`** | `mean_quality` | **+0.01240** | +0.01324 | **10/10** | **0.0020** | **0.0020** | **0.0020** | **[+0.00806, +0.01660]** |

**Per-Domain Table (`BiCaR-Hier+PD` vs. `BiCaR-Shared+PD` relative to `PD-Base`):**

| Benchmark: Domain | Hier Pooled $\Delta Q$ | Hier `mixed` $\Delta Q$ | Hier `mixed` $\Delta$ID-Q | Shared Pooled $\Delta Q$ | Shared `mixed` $\Delta Q$ | Hier $\Delta\log c$ MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `RB: MBPP` | -0.00293 | **+0.01254** | **+0.03726** | -0.00115 | **+0.01564** | -0.53286 |
| `RB: Chinese-Eval` | **+0.00750** | +0.00433 | -0.00343 | +0.00557 | +0.00172 | -0.31026 |
| `RB: GSM8K` | +0.00153 | **+0.00661** | **+0.01427** | +0.00206 | **+0.00637** | -0.15141 |
| `RB: Enterprise-NLP` | -0.00119 | -0.00107 | -0.00076 | +0.00130 | +0.00073 | -0.01201 |
| `RB: MMLU` | +0.00012 | +0.00057 | +0.00069 | +0.00055 | +0.00021 | -0.02749 |
| `SP: RAGBench` | **+0.00466** | **+0.00468** | +0.00408 | +0.00238 | +0.00289 | -0.14476 |
| `SP: MMLU-Pro` | **+0.00450** | +0.00250 | -0.00053 | +0.00329 | +0.00165 | -0.05357 |
| `SP: GPQA` | -0.00272 | -0.00195 | +0.00328 | +0.00017 | +0.00262 | -0.00792 |
| `SP: MuSR` | +0.00210 | +0.00316 | +0.00139 | +0.00302 | +0.00488 | -0.08286 |
| `SP: MATH` | -0.00001 | +0.00028 | -0.00061 | +0.00230 | +0.00096 | -0.03098 |

**Key Structural Diagnosis:**
1. **Why `BiCaR-Shared+PD` outperforms `BiCaR-Hier+PD` on LODO (`10/10` vs. `8/10` on `mixed_uniform`, `9/10` vs. `6/10` pooled):** On prompt-driven domain shifts without single-model price shocks, per-model $p_m=2$ parameters add estimation variance on noisy/small domains (`SP:GPQA` $-0.272\text{ pp}$ vs. Shared $+0.017\text{ pp}$; `RB:Enterprise-NLP` $-0.119\text{ pp}$ vs. Shared $+0.130\text{ pp}$; `SP:MATH` $-0.001\text{ pp}$ vs. Shared $+0.230\text{ pp}$). Only tokenizer-shifted `Chinese-Eval` ($+0.750\text{ pp}$ vs. $+0.557\text{ pp}$) and long-context `RAGBench`/`MMLU-Pro` benefit from the per-model layer in LODO.
2. **Multiplicity Caution on `mixed_uniform`:** For `BiCaR-Hier+PD`, unadjusted exact Wilcoxon ($p = 0.0371$) and permutation ($p = 0.0293$) pass $\alpha=0.05$, but 3-pacer Holm-Bonferroni yields $p_{\text{Holm},3} = 0.1113$ (and 12-test omnibus $p_{\text{Holm},12} = 0.2969$). By contrast, `BiCaR-Shared+PD` on `mixed_uniform` ($p = 0.00195$) easily survives even 12-test Holm ($p_{\text{Holm},12} = 0.0234$).
3. **H5 Mechanism Correlation Scope Restriction:** Across the 10 domains, absolute MAE reduction vs. $\Delta Q$ (`BiCaR-Hier+PD - PD-Base`) yields:
   - `mixed_uniform` (all 3 budgets): **Pearson $r = 0.8934$ ($p = 0.00050$)**, **Spearman $\rho = 0.9515$ ($p = 2.28\times 10^{-5}$)**, leave-one-domain-out $\rho \in [0.933, 0.983]$. (The paper's $r = 0.874, \rho = 0.939$ came from `ablations_robustness.json`'s `mixed_uniform` $b_{\mathrm{frac}}=0.20$ slice.)
   - **Pooled across all 3 schedules:** collapses to **Pearson $r = 0.0426$ ($p = 0.907$)**, **Spearman $\rho = 0.3576$ ($p = 0.310$)**.
   - `ood_front_burst`: $r = -0.2388$ ($p = 0.506$), $\rho = 0.2606$; `ood_mid_burst`: $r = -0.3486$ ($p = 0.324$), $\rho = 0.2242$.

---

## 3. Recomputed Multi-Level Clustered Inference — Suite 3 (Price Shocks)

Because $3\times$/$5\times$ multipliers are nested inside target models and all cells per dataset share one fold and identical base streams, we report **every** aggregation level explicitly—from pseudoreplicated stream-level ($n=280$) to cell-level ($n=14$ / $n=10$), **model-level ($n=7$ / contextual $n=5$)**, and **dataset-level ($n=3$)**.

### 3.1 Overall Stream Quality (`mean_quality`) Across All Aggregation Levels

| Comparison | Aggregation Level | $n$ | Mean $\Delta$ | Median $\Delta$ | [Min, Max] | Wins | Exact Wilcoxon $p$ | Exact Sign $p$ | Exact Perm $p$ | Cluster Boot 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **BiCaR-Hier+PD vs PD-Base** | Stream (naive) | 280 | +0.00467 | +0.00354 | [-0.01750, +0.05273] | 202/280 | $2.39\times 10^{-16}$ | $1.10\times 10^{-14}$ | 0.0001 | [+0.00358, +0.00579] |
| | Cell (model×mult) | 14 | +0.00467 | +0.00337 | [+0.00028, +0.01771] | **14/14** | **0.00012** | **0.00012** | **0.00012** | **[+0.00254, +0.00728]** |
| | Contextual Cell | 10 | +0.00588 | +0.00511 | [+0.00028, +0.01771] | **10/10** | **0.00195** | **0.00195** | **0.00195** | **[+0.00312, +0.00912]** |
| | **Unique Model** | **7** | **+0.00467** | **+0.00392** | **[+0.00115, +0.01022]** | **7/7** | **0.01562** | **0.01562** | **0.01562** | **[+0.00276, +0.00687]** |
| | **Contextual Model** | **5** | **+0.00588** | **+0.00447** | **[+0.00380, +0.01022]** | **5/5** | **0.06250*** | **0.06250*** | **0.06250*** | **[+0.00398, +0.00829]** |
| | **Dataset** | **3** | +0.00441 | +0.00539 | [+0.00166, +0.00620] | **3/3** | 0.25000* | 0.25000* | 0.25000* | [+0.00166, +0.00620] |
| **BiCaR-Shared+PD vs PD-Base** | Cell (model×mult) | 14 | +0.00107 | +0.00108 | [-0.00196, +0.00450] | 10/14 | 0.04944 | 0.17957 | 0.05212 | [+0.00015, +0.00207] |
| | **Unique Model** | **7** | +0.00107 | +0.00139 | [-0.00105, +0.00348] | 5/7 | **0.15625** | 0.45312 | 0.17188 | [-0.00003, +0.00217] |
| | Contextual Model | 5 | +0.00063 | +0.00007 | [-0.00105, +0.00348] | 3/5 | **0.62500** | 1.00000 | 0.56250 | [-0.00060, +0.00212] |
| **BiCaR-Hier+EMA vs EMA-Pacer** | Cell (model×mult) | 14 | +0.00384 | +0.00372 | [-0.00155, +0.01040] | 11/14 | **0.00171** | 0.05737 | **0.00110** | **[+0.00216, +0.00572]** |
| | **Unique Model** | **7** | **+0.00384** | **+0.00313** | **[+0.00191, +0.00656]** | **7/7** | **0.01562** | **0.01562** | **0.01562** | **[+0.00276, +0.00505]** |
| | Contextual Model | 5 | +0.00392 | +0.00313 | [+0.00191, +0.00656] | **5/5** | 0.06250* | 0.06250* | 0.06250* | [+0.00248, +0.00537] |
| | Dataset | 3 | +0.00392 | +0.00365 | [+0.00342, +0.00468] | **3/3** | 0.25000* | 0.25000* | 0.25000* | [+0.00342, +0.00468] |
| **BiCaR-Hier+PW vs PW-Pacer** | Cell (model×mult) | 14 | +0.00534 | +0.00474 | [+0.00090, +0.01566] | **14/14** | **0.00012** | **0.00012** | **0.00012** | **[+0.00350, +0.00755]** |
| | **Unique Model** | **7** | **+0.00534** | **+0.00470** | **[+0.00296, +0.00912]** | **7/7** | **0.01562** | **0.01562** | **0.01562** | **[+0.00390, +0.00711]** |
| | Contextual Model | 5 | +0.00543 | +0.00453 | [+0.00296, +0.00912] | **5/5** | 0.06250* | 0.06250* | 0.06250* | [+0.00342, +0.00776] |
| | Dataset | 3 | +0.00528 | +0.00510 | [+0.00504, +0.00569] | **3/3** | 0.25000* | 0.25000* | 0.25000* | [+0.00504, +0.00569] |
| **BiCaR-Hier+PD vs Shared+PD** | Cell (model×mult) | 14 | +0.00360 | +0.00213 | [-0.00143, +0.01604] | 11/14 | **0.01074** | 0.05737 | **0.01001** | **[+0.00127, +0.00632]** |
| | Contextual Cell | 10 | +0.00525 | +0.00318 | [+0.00090, +0.01604] | **10/10** | **0.00195** | **0.00195** | **0.00195** | **[+0.00259, +0.00834]** |
| | **Unique Model** | **7** | +0.00360 | +0.00385 | [-0.00092, +0.00919] | 6/7 | **0.07812** | 0.12500 | 0.06250 | **[+0.00105, +0.00620]** |
| | Contextual Model | 5 | +0.00525 | +0.00513 | [+0.00171, +0.00919] | **5/5** | 0.06250* | 0.06250* | 0.06250* | [+0.00296, +0.00742] |

*\*Exact mathematical floor for two-sided exact Wilcoxon/sign/permutation test ($p_{\min}(5) = 0.0625$, $p_{\min}(3) = 0.2500$).*

### 3.2 Post-Shock Quality (`ood_quality`, $t \ge T/3$) Across All Aggregation Levels

| Comparison | Aggregation Level | $n$ | Mean $\Delta$ | Median $\Delta$ | Wins | Exact Wilcoxon $p$ | Exact Sign $p$ | Exact Perm $p$ | Cluster Boot 95% CI |
| --- | --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **BiCaR-Hier+PD vs PD-Base** | Cell (model×mult) | 14 | +0.00577 | +0.00347 | 11/14 | **0.00403** | 0.05737 | **0.00269** | **[+0.00255, +0.00970]** |
| | Contextual Cell | 10 | +0.00764 | +0.00664 | 9/10 | **0.00586** | **0.02148** | **0.00586** | **[+0.00348, +0.01246]** |
| | **Unique Model** | **7** | **+0.00577** | **+0.00489** | **7/7** | **0.01562** | **0.01562** | **0.01562** | **[+0.00282, +0.00910]** |
| | Contextual Model | 5 | +0.00764 | +0.00547 | **5/5** | 0.06250* | 0.06250* | 0.06250* | [+0.00468, +0.01098] |
| | Dataset | 3 | +0.00549 | +0.00749 | **3/3** | 0.25000* | 0.25000* | 0.25000* | [+0.00112, +0.00785] |
| **BiCaR-Shared+PD vs PD-Base** | **Unique Model** | **7** | +0.00062 | +0.00030 | 4/7 | **0.57812** | 1.00000 | 0.46875 | [-0.00077, +0.00212] |
| **BiCaR-Hier+EMA vs EMA-Pacer** | Cell (model×mult) | 14 | +0.00275 | +0.00327 | 9/14 | **0.13525** | 0.42395 | 0.08911 | [+0.00006, +0.00562] |
| | **Unique Model** | **7** | +0.00275 | +0.00279 | 5/7 | **0.07812** | 0.45312 | 0.06250 | [+0.00076, +0.00485] |
| | Contextual Model | 5 | +0.00264 | +0.00279 | 3/5 | **0.31250** | 1.00000 | 0.25000 | [+0.00003, +0.00526] |
| **BiCaR-Hier+PW vs PW-Pacer** | Cell (model×mult) | 14 | +0.00632 | +0.00475 | 13/14 | **0.00037** | **0.00183** | **0.00037** | **[+0.00354, +0.00976]** |
| | **Unique Model** | **7** | **+0.00632** | **+0.00521** | **7/7** | **0.01562** | **0.01562** | **0.01562** | **[+0.00402, +0.00917]** |
| | Contextual Model | 5 | +0.00712 | +0.00523 | **5/5** | 0.06250* | 0.06250* | 0.06250* | [+0.00410, +0.01036] |
| **BiCaR-Hier+PD vs Shared+PD** | **Unique Model** | **7** | +0.00516 | +0.00485 | 6/7 | **0.07812** | 0.12500 | 0.06250 | **[+0.00156, +0.00892]** |
| | Contextual Model | 5 | +0.00737 | +0.00783 | **5/5** | 0.06250* | 0.06250* | 0.06250* | [+0.00373, +0.01084] |

**Per-Model Suite 3 Detail (`BiCaR-Hier+PD` vs. `PD-Base`, $n = 7$):**
- `SPROUT | openai-gpt-4o-mini`: overall **`+1.022 pp`** (`3x` `+0.274`, `5x` `+1.771`), post-shock **`+1.352 pp`** (`3x` `+0.230`, `5x` `+2.474`).
- `RB | gpt-3.5-turbo-1106`: overall **`+0.697 pp`** (`3x` `+0.420`, `5x` `+0.975`), post-shock **`+1.023 pp`** (`3x` `+0.607`, `5x` `+1.439`).
- `SPROUT | openai-o3-mini`: overall **`+0.447 pp`** (`3x` `+0.291`, `5x` `+0.602`), post-shock **`+0.489 pp`** (`3x` `+0.255`, `5x` `+0.722`).
- `SPROUT | wxai-llama-3-3-70b-instruct`: overall **`+0.392 pp`** (`3x` `+0.028`, `5x` `+0.756`), post-shock **`+0.407 pp`** (`3x` `-0.140`, `5x` `+0.953`).
- `RB | zero-one-ai/Yi-34B-Chat`: overall **`+0.380 pp`** (`3x` `+0.038`, `5x` `+0.722`), post-shock **`+0.547 pp`** (`3x` `+0.034`, `5x` `+1.060`).
- `AutoBench | Deepseek-v4-flash-0731`: overall **`+0.216 pp`** (`3x` `+0.048`, `5x` `+0.383`), post-shock **`+0.187 pp`** (`3x` `-0.065`, `5x` `+0.439`).
- `AutoBench | Gpt-5.6-luna`: overall **`+0.115 pp`** (`3x` `+0.143`, `5x` `+0.088`), post-shock **`+0.037 pp`** (`3x` `+0.079`, `5x` `-0.005`).

**Separate $3\times$ vs. $5\times$ Audit (`BiCaR-Hier+PD`, $n=7$):**
- **Overall quality:** Unanimous $7/7$ ($p = 0.01562$) on **both** $3\times$ ($+0.177\text{ pp}$, boot CI $[+0.077, +0.287]$) and $5\times$ ($+0.757\text{ pp}$, boot CI $[+0.427, +1.149]$).
- **Post-shock quality:** Significant on $5\times$ ($+1.012\text{ pp}$, $6/7$, $p = 0.0312$, CI $[+0.507, +1.588]$), **not significant** on $3\times$ ($+0.143\text{ pp}$, $5/7$, $p = 0.2188$, CI $[-0.014, +0.324]$).
- **Holm-Bonferroni across the 3 pacers at $n=7$ (overall):** $p_{\text{Holm},3} = 3 \times 0.015625 = \mathbf{0.046875} < 0.05$ for PD, EMA, and Pathwise! (Note: under an omnibus 12-test clustered family spanning LODO + Suite 3, $p_{\text{Holm},12} = 0.1875$ solely because $n=7$ cannot produce $p < 0.015625$.)

### 3.3 Suite 4 Controls Audit (`180` streams)
- `Pure_ID_Control | RouterBench`: $+0.041\text{ pp}$ ($3/3$ budgets, exact $p = 0.25$; naive $n=30$, $p = 0.662$).
- `Pure_ID_Control | SPROUT`: $+0.074\text{ pp}$ ($2/3$ budgets, exact $p = 0.50$; naive $n=30$, $p = 0.164$).
- `UniformShift_5shot_PromptVisible`: $+0.026\text{ pp}$ ($3/3$ budgets, $3/6$ budget×sched, $p = 0.4375$; naive $n=60$, $p = 0.636$).
- `UniformShift_5shot_WrapperHidden`: **$-0.278\text{ pp}$** ($0/3$ budgets, $0/6$ budget×sched, exact $p = 0.0312$, boot CI $[-0.318, -0.242]\text{ pp}$)—a consistent, small estimation-noise drag from the unobservable 50/50 0-shot/5-shot wrapper mixture, well within H3's $\pm 0.50\text{ pp}$ tolerance.

---

## 4. Section 09 Budget Fairness & Spend-Confounding Audit (Suites 1–4)

### 4.1 Budget Ratio Distribution, Violation Rates ($>1\%$ / $>5\%$), and Hard-Cap Fallback

| Suite | Method | Mean $B/b$ | Median $B/b$ | p95 $B/b$ | Max $B/b$ | Viol $>1\%$ | Viol $>5\%$ | Mean Fallback |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **S1: SPROUT** ($n=450$) | Static-Lambda | 0.9784 | 1.0026 | 1.0198 | 1.0334 | 20.0% | 0.0% | 27.22% |
| | PD-Base | 0.9917 | 0.9940 | 1.0035 | 1.0301 | 1.6% | 0.0% | 0.12% |
| | **BiCaR-Hier+PD** | 0.9946 | 0.9958 | 1.0046 | **1.0632** | **2.7%** | **0.2%** | 0.13% |
| | BiCaR-Shared+PD | 0.9934 | 0.9952 | 1.0036 | 1.0340 | 1.8% | 0.0% | 0.11% |
| | EMA-Pacer / BiCaR+EMA | 0.9908 / 0.9925 | 0.9920 / 0.9931 | 1.0015 / 1.0027 | 1.0231 / 1.0266 | 2.4% / 2.2% | 0.0% / 0.0% | 0.07% / 0.08% |
| | Pathwise / BiCaR+PW | 1.0003 / 1.0011 | 0.9994 / 0.9995 | 1.0076 / 1.0099 | 1.0380 / **1.0782** | 3.3% / **4.9%** | 0.0% / **0.2%** | 0.11% / 0.16% |
| | TrueC-PD (Oracle) | 0.9895 | 0.9928 | 1.0000 | 1.0024 | 0.0% | 0.0% | 0.03% |
| **S2: RouterBench** ($n=450$) | Static-Lambda | 0.9568 | 1.0008 | 1.0244 | 1.0355 | 15.6% | 0.0% | 30.95% |
| | PD-Base | 0.9882 | 0.9988 | 1.0027 | 1.0274 | 1.3% | 0.0% | 0.13% |
| | **BiCaR-Hier+PD** | 0.9888 | 0.9988 | 1.0006 | 1.0253 | **0.2%** | 0.0% | **0.05%** |
| | BiCaR-Shared+PD | 0.9887 | 0.9989 | 1.0012 | 1.0225 | 0.9% | 0.0% | 0.06% |
| | EMA-Pacer / BiCaR+EMA | 0.9874 / 0.9876 | 0.9963 / 0.9963 | 1.0027 / 1.0006 | 1.0255 / 1.0387 | 2.0% / 0.9% | 0.0% / 0.0% | 0.09% / 0.05% |
| | Pathwise / BiCaR+PW | 0.9997 / 0.9997 | 0.9995 / 0.9995 | 1.0037 / 1.0017 | 1.0292 / 1.0252 | 1.1% / 1.3% | 0.0% / 0.0% | 0.07% / 0.08% |
| **S3: Price Shocks All** ($n=280$) | Static-Lambda | 0.8818 | 1.0014 | 1.0161 | 1.0476 | 8.2% | 0.0% | 16.57% |
| | PD-Base | 1.0031 | 0.9996 | 1.0325 | **1.2267** | 9.6% | 4.6% | 0.75% |
| | **BiCaR-Hier+PD** | 1.0036 | 0.9988 | 1.0497 | **1.1956** | **11.4%** | **5.0%** | 0.84% |
| | BiCaR-Shared+PD | 1.0028 | 0.9994 | 1.0279 | 1.1197 | 10.4% | 3.9% | 0.63% |
| | EMA-Pacer / BiCaR+EMA | 1.0012 / 1.0015 | 0.9976 / 0.9969 | 1.0324 / 1.0385 | 1.1709 / **1.2141** | 9.3% / **15.7%** | 3.6% / **4.3%** | 0.60% / 0.61% |
| | Pathwise / BiCaR+PW | 1.0075 / 1.0077 | 0.9999 / 0.9997 | 1.0407 / 1.0422 | **1.2692** / **1.2204** | 14.3% / **17.1%** | 3.9% / 3.6% | 0.67% / 0.53% |
| | TrueC-PD (Oracle) | 0.9940 | 0.9968 | 1.0001 | 1.0037 | 0.0% | 0.0% | 0.04% |
| *S3: SPROUT* ($n=120$) | PD / **BiCaR+PD** / BiCaR+PW | 1.0008 / 1.0010 / 1.0058 | 0.9997 / 0.9979 / 1.0003 | 1.0204 / 1.0264 / 1.0262 | 1.0653 / **1.0713** / **1.1418** | 9.2% / **11.7%** / **17.5%** | 2.5% / **3.3%** / 2.5% | 0.65% / 0.54% / 0.48% |
| *S3: RouterBench* ($n=80$) | PD / **BiCaR+PD** / BiCaR+PW | 0.9999 / 0.9993 / 0.9998 | 0.9999 / 0.9996 / 0.9995 | 1.0017 / 1.0004 / 1.0001 | 1.0185 / **1.0012** / 1.0191 | 1.2% / **0.0%** / 1.2% | 0.0% / 0.0% / 0.0% | 0.14% / **0.03%** / 0.04% |
| *S3: AutoBench* ($n=80$) | PD / **BiCaR+PD** / BiCaR+PW | 1.0098 / 1.0117 / 1.0186 | 0.9972 / 0.9961 / 1.0008 | 1.0918 / 1.0989 / 1.0918 | 1.2267 / **1.1956** / **1.2204** | 18.8% / **22.5%** / **32.5%** | **12.5% / 12.5%** / 8.8% | 1.51% / 2.10% / 1.10% |
| **S4: Controls All** ($n=180$) | Static / PD / **BiCaR+PD** | 0.9899 / 0.9183 / 0.9147 | 1.0003 / 0.9669 / 0.9647 | 1.0026 / 1.0009 / 0.9999 | 1.0090 / 1.0058 / 1.0030 | **0.0% / 0.0% / 0.0%** | **0.0% / 0.0% / 0.0%** | 25.36% / 0.05% / 0.02% |

### 4.2 Spend-Confounding Audit: Spearman($\Delta B/b, \Delta Q$), Equal-Spend Subsets, and Lagrangian Adjustment

We test whether BiCaR's quality gains are an artifact of spending marginally more of the budget than the base pacer via four independent checks: (i) Spearman correlation between $\Delta(B/b) = (B/b)_{\text{BiCaR}} - (B/b)_{\text{Base}}$ and $\Delta Q = Q_{\text{BiCaR}} - Q_{\text{Base}}$; (ii) OLS intercept $\hat{\alpha}$ at $\Delta(B/b) = 0$; (iii) mean $\Delta Q$ restricted to streams where **BiCaR spent $\le$ Base** ($\Delta(B/b) \le 0$); and (iv) first-order Lagrangian spend-adjusted net quality $\Delta Q_{\text{net}} = \Delta Q - \bar{\lambda}_{\text{Base}}(C_{\text{BiCaR}} - C_{\text{Base}})$.

| Suite (BiCaR-Hier+PD vs PD-Base) | Mean $\Delta(B/b)$ | % Streams BiCaR $>$ PD | Spearman $\rho_S(\Delta B/b, \Delta Q)$ | Spearman $p$ | Raw Mean $\Delta Q$ | OLS Intercept ($\Delta B/b=0$) | Mean $\Delta Q$ when $\Delta B/b \le 0$ ($n$) | Lagrangian Net $\Delta Q_{\text{net}}$ (Cluster $p$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **S1: SPROUT** ($n=450$) | +0.00285 | 74.9% | **-0.0577** | 0.222 | +0.00171 | +0.00187 | **+0.00287** ($n=113$) | +0.00143 ($p=0.438$) |
| **S2: RouterBench** ($n=450$) | +0.00059 | 54.0% | **+0.1354** | 0.0040 | +0.00101 | +0.00097 | +0.00019 ($n=207$) | +0.00102 ($p=0.812$) |
| *S2: `mixed_uniform`* ($n=150$) | **-0.00034** | — | **-0.2500** | 0.0020 | **+0.00460** | — | — | — |
| *S2: `ood_front_burst` / `mid_burst`* | +0.00086 / +0.00127 | — | +0.3974 / +0.3583 | $<10^{-5}$ | -0.00058 / -0.00099 | — | — | — |
| **LODO Pooled** ($n=900$) | +0.00172 | 64.4% | +0.0631 | 0.0585 | +0.00136 | +0.00138 | +0.00113 ($n=320$) | +0.00122 ($p=0.375$) |
| **LODO `mixed_uniform`** ($n=300$) | +0.00127 | 54.0% | **-0.1107** | 0.0554 | **+0.00317** | **+0.00338** | **+0.00405** ($n=138$) | +0.00311 ($p=0.0645^\dagger$) |
| *(BiCaR-Shared+PD `mixed_uniform`)* | +0.00062 | 51.0% | **-0.2035** | 0.00039 | **+0.00377** | **+0.00396** | **+0.00547** ($n=147$) | **+0.00377 ($p=0.0020$)** |
| **S3: Price Shocks All** ($n=280$) | +0.00046 | **38.9%** | **-0.1701** | **0.0043** | **+0.00467** | **+0.00469** | **+0.00602** ($n=171$) | **+0.00499 ($p=0.0312$)** |
| **S3: Contextual** ($n=200$) | **-0.00012** | **36.5%** | **-0.1732** | **0.0142** | **+0.00588** | **+0.00587** | **+0.00718** ($n=127$) | **+0.00586 ($5/5, p=0.0625$)** |
| *S3: SPROUT* ($n=120$) | +0.00018 | 42.5% | -0.1596 | 0.0816 | +0.00620 | +0.00621 | **+0.00784** ($n=69$) | +0.00614 |
| *S3: RouterBench* ($n=80$) | **-0.00056** | **27.5%** | -0.1759 | 0.118 | +0.00539 | +0.00521 | **+0.00638** ($n=58$) | +0.00544 |
| *S3: AutoBench* ($n=80$) | +0.00191 | 45.0% | **-0.2575** | 0.0211 | +0.00166 | +0.00178 | **+0.00267** ($n=44$) | +0.00284 |
| **S4: Controls All** ($n=180$) | **-0.00353** | **31.7%** | +0.2698‡ | 0.00025 | -0.00044 | -0.00030 | -0.00117 ($n=123$) | -0.00030 ($p=0.875$) |

*$^\dagger$On LODO `mixed_uniform`, Lagrangian spend adjustment moves `BiCaR-Hier+PD` from $p = 0.0371$ ($8/10$) to $p = 0.0645$ ($7/10$) because `SP:MATH` shifts from $+0.028\text{ pp}$ raw to $-0.025\text{ pp}$ net after deducting $+0.60\%$ higher spend; `BiCaR-Shared+PD` remains $10/10$ ($p = 0.0020$).  
‡Suite 4 pooled Spearman ($+0.270$) is a cross-regime Simpson effect (`WrapperHidden` has $\Delta B/b = -0.0094, \Delta Q = -0.278\text{ pp}$ vs. `Pure_ID SPROUT` $+0.0057, +0.074\text{ pp}$); within every individual Suite 4 regime, Spearman $p \ge 0.17$.*

**Three Critical Section 09 Findings:**
1. **Quality Gains Are Not Spend-Confounded:** In every regime where BiCaR actually wins (`S1 SPROUT`, `LODO mixed_uniform`, `S2 mixed_uniform`, and `Suite 3` across all three benchmarks), Spearman($\Delta B/b, \Delta Q$) is **negative** ($-0.058$ to $-0.258$) and BiCaR's quality gain is **larger on the streams where it spends less or equal budget** than `PD-Base` (e.g., $+0.718\text{ pp}$ vs. $+0.588\text{ pp}$ on S3 contextual; $+0.405\text{ pp}$ vs. $+0.317\text{ pp}$ on LODO `mixed_uniform`). On Suite 3, `BiCaR-Hier+PD` spends *less* than `PD-Base` on $61.1\%$ of all streams ($63.5\%$ contextual) and retains $6/7$ model-level net wins ($p = 0.0312$; $5/5$ contextual) after exact Lagrangian spend adjustment.
2. **Small Systematic Utilization Lift on S1 SPROUT Must Be Disclosed:** On S1 SPROUT, `BiCaR-Hier+PD` utilizes $+0.285\%$ more of the target budget than `PD-Base` ($0.9946$ vs. $0.9917$, higher on $74.9\%$ of streams) because calibrated ex-ante cost estimates trigger slightly less conservative pacing when $\rho < 1$ (`RAGBench`, `MMLU-Pro`, `MATH`). Although not positively correlated with $\Delta Q$ ($\rho_S = -0.058$), deducting $\bar{\lambda}_{\text{PD}}\Delta C$ reduces `SP:MATH` `mixed_uniform` slightly below zero, nudging `BiCaR-Hier+PD` `mixed_uniform` from $p = 0.0371$ to $p = 0.0645$ (while `BiCaR-Shared+PD` stays $10/10$, $p = 0.0020$).
3. **Tail Budget Violations Must Be Disclosed Honestly & Paper's `max 1.063` Claim Retracted:** Calling the enforcement mechanism a strict hard cap without reporting tail violations is misleading:
   - On **S1 SPROUT**, `BiCaR-Hier+Pathwise` reaches **$B/b = 1.0782$** (`MATH`, $b=0.10$, seed 3; $+7.82\%$) and `BiCaR-Hier+PD` reaches **$1.0632$** (`GPQA`, $b=0.10$, seed 8; $+6.32\%$), directly contradicting Section 8's statement *"SPROUT/RouterBench remain tightly centered at $B/b \in [0.988, 1.001]$, max $1.063$"*.
   - On **S3 SPROUT Price Shocks**, `BiCaR-Hier+PD` violates $>1\%$ on **$11.7\%$** of streams and $>5\%$ on **$3.3\%$** (max **$1.0713$**), vs. `PD-Base` $9.2\%$ / $2.5\%$ (max $1.0653$); `Pathwise` reaches **$1.1418$–$1.1550$**.
   - On **S3 AutoBench**, all dynamic pacers suffer severe single-call heavy-tail overruns (`BiCaR-Hier+PD`: **$22.5\%$** $>1\%$, **$12.5\%$** $>5\%$, max **$1.1956$**; `PD-Base`: $18.8\%$ / $12.5\%$, max $1.2267$; `Pathwise-Pacer`: max $1.2692$), whereas `TrueC-PD` maintains $0.0\%$ violations $>1\%$ everywhere.

---

## 5. Concrete Statistical Repair Prescriptions for the Manuscript

1. **Replace All Stream-Level $p$-Values with Multi-Level Clustered Reporting:** Report cluster-level inference as the primary statistical evidence—`n = 10` LODO domains (pooled and stratified by schedule) and `n = 7` unique target models in Suite 3 (alongside `n = 14` cells, `n = 5` contextual models, and `n = 3` datasets)—explicitly stating exact Wilcoxon, exact sign, exact permutation $p$-values, cluster-level bootstrap 95% CIs, win counts, and the small-$n$ mathematical power floors ($p_{\min}(5)=0.0625$, $p_{\min}(3)=0.25$).
2. **Retract / Reframe the Three Unsupported Claims:**
   - **Retract** *"Holm-significant SPROUT LODO gains across all 3 pacers ($p_{\text{Holm}} \le 0.0206$)"* — report accurately that pooled across all schedules, `BiCaR-Hier` is non-significant at the domain level ($6/10$, $p = 0.322$), whereas **`BiCaR-Shared+PD`** is domain-level significant pooled ($9/10$, $p = 0.0098$) and unanimous ($10/10$, $p = 0.00195$) on `mixed_uniform`, and **`BiCaR-Hier+PD`** is domain-level significant on `mixed_uniform` ($8/10$, unadjusted $p = 0.0371$, permutation $p = 0.0293$, CI $[+0.087, +0.579]\text{ pp}$, $p_{\text{Holm},3}=0.111$).
   - **Retract** *"Holm-significant RouterBench ID-slice recovery ($p_{\text{Holm}} = 0.0090$)"* — reframe as regime-conditional $\rho > 1$ starvation recovery (`MBPP`, `GSM8K`), not a domain-wide uniform effect ($2/5$ on RB, $p = 0.8125$; $6/10$ overall, $p = 0.1309$).
   - **Restrict** the H5 10-domain mechanism law ($r = 0.893, \rho = 0.952$) explicitly to **interleaved `mixed_uniform` streams** (disclosing $r = 0.043, \rho = 0.358$ when burst schedules are pooled).
3. **Elevate the Genuine Surviving Core Narrative:** Under rigorous clustered inference, three pillars stand firmly: (i) **Universal billing calibration** ($10/10$ LODO domains, $p = 0.00195$, $-31.5\%$ MAE); (ii) **Exact Theorem 1b regime separation on LODO**—`BiCaR-Shared+PD` wins $10/10$ ($p = 0.00195$) and `BiCaR-Hier+PD` wins $8/10$ ($p = 0.0371$) on interleaved `mixed_uniform` streams vs. $4/10$–$5/10$ ($p \ge 0.77$) on contiguous bursts; and (iii) **Unanimous $7/7$ model-level API price-shock adaptation** ($p = 0.0156$, 3-pacer $p_{\text{Holm},3} = 0.0469$ overall for all three pacers; $7/7$, $p = 0.0156$ post-shock for PD and Pathwise, while `BiCaR-Shared` fails at $p = 0.1562$/$0.5781$), achieved **without** budget over-spending confounding (Spearman $\rho_S = -0.170$, $p = 0.0043$), paired with full disclosure of tail budget violations (`max 1.0782` S1, `max 1.1418–1.1550` S3 SPROUT, `max 1.1956–1.2692` S3 AutoBench) and within-dataset shared-fold/base-stream nesting.
