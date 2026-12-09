## 7.8 Post-Review Corrections and New Experiments (2026-12-09)

This section was added after an examiner-style review. It corrects claims that the evidence does not support, and it reports new experiments. Where this section and an earlier sentence in the thesis disagree, this section takes precedence. Every number below comes from a re-run logged in `review_fixes_2026-12-09/` or from a committed result file that was checked against a re-run. The full list of changes, commands and runtimes is in `CHANGES_2026-12-09.md`, and the environments are described in `REPRODUCIBILITY.md`.

**Environments.** The *pinned* environment is Python 3.11.18, numpy 1.24.3, scipy 1.11.1, pandas 2.0.3, scikit-learn 1.3.0 and pyarrow 11.0.0, matching `PROJECT_OMEGA_INFINITY/06_INDEPENDENT_VERIFICATION/requirements_pinned.txt`. In this environment the re-runs of Suite 5, X4v2 (E3 statistics) and the Table 5.1 PD-Base/TrueC rows reproduce the committed values exactly. The *current* environment is Python 3.13.5, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1 and scikit-learn 1.9.1. There, results that use learned predictors (ExtraTrees, Ridge pipelines) drift by up to a few tenths of a percentage point, while the LP-oracle values are unchanged. Current-environment values are reported as a sensitivity check.

### 7.8.1 The "+1.64 pp" BiCaR-Shared advantage is a single-domain result

The `+1.64 pp` (`+1.641`) BiCaR-Shared − EWMA-PM gap, and the `+1.86 pp` (`+1.886`) BiCaR-Hier-Clip − EWMA-PM gap, come from **one Suite-5 matched-spend Pareto cell**. That cell is `RB_MBPP_mixed`: RouterBench, Ridge backbone, held-out domain MBPP, split 101, averaged over 7 budgets × 5 seeds. The cell does not support a general claim.

| Scope (BiCaR-Shared − EWMA-PM, pp) | Committed = pinned re-run | Current-env re-run |
| :--- | ---: | ---: |
| `RB_MBPP_mixed` (the quoted cell) | `+1.641` | `+1.955` |
| `FB_5x_deepseekr1` | `+0.083` | `+0.103` |
| `FB_MBPP_mixed` | `−1.106` | `−1.234` |
| `SP_5x_gpt4omini` | `−1.627` | `−1.577` |
| **Mean / median over all 4 Pareto scenarios** | **`−0.252` / `−0.512`** (2/4 positive) | `−0.188` / `−0.566` |
| Suite 1, RouterBench Ridge, 5 held-out domains (nominal-budget quality): mean / median | `+0.497` / `+0.313` (5/5 positive, exact Wilcoxon `p = 0.0625`, the minimum possible for n = 5) | `+0.483` / `+0.433` |
| Suite 1, RouterBench Ridge without MBPP | `+0.306` | `+0.36` |
| Suite 1, all 20 dataset × backbone × domain cells: mean / median | `+0.233` / `+0.191` (16/20 positive) | `+0.258` / `+0.227` (17/20) |

**Corrected claim.** On RouterBench with a linear Ridge backbone, BiCaR-Shared improves on EWMA-PM on all 5 held-out domains (mean `+0.50`, median `+0.31 pp`, range `+0.07` to `+1.26 pp`). Its largest gain is on MBPP (`+1.26 pp` in Suite 1, `+1.64 pp` on the Suite-5 Pareto frontier). Across all four matched-spend Pareto scenarios it does **not** beat EWMA-PM on average.

### 7.8.2 "No difference without cost shift" is inconclusive, not demonstrated

Contrast E3 compares ExtraTrees + ValTuned + EWMA-PM against ExtraTrees + ValTuned + None, at matched realised spend. Each fresh domain is one cluster (n = 14). The test is a t-based two one-sided tests (TOST) procedure with 2000-draw bootstrap CIs. Results (committed curves = pinned re-run):

| Regime | Mean (pp) | Median | Wins | 95% CI | TOST p at ±0.20 / ±0.25 / ±0.30 pp | Equivalent at α = 0.05? |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| ID_Stationary | `−0.0701` | `+0.0001` | 7/14 | `[−0.638, +0.390]` | `0.320` / `0.260` / `0.206` | No (any margin) |
| LODO_Stationary | `+0.0625` | `+0.0696` | 8/14 | `[−0.211, +0.339]` | `0.171` / `0.101` / `0.056` | No (any margin) |
| LODO_Stationary without `kandk` (post-hoc) | `−0.0151` | `+0.0644` | 7/13 | `[−0.255, +0.206]` | `0.083` / `0.043` / `0.021` | Nominally yes at ±0.25 and ±0.30, but only after a post-hoc exclusion |

In the current environment, neither stationary regime is equivalent at any margin. For ID_Stationary: mean `−0.4196`, TOST p `0.754` / `0.687` at ±0.25 / ±0.30, Wilcoxon `p = 0.0166`. For LODO_Stationary: mean `+0.3283`, TOST p `0.641` / `0.552`.

**Corrected claim.** Under stationary costs, the EWMA-PM effect is small, and its point estimate lies within ±0.1 pp of zero. However, equivalence within ±0.25 pp or ±0.30 pp is **not established** (all TOST p > 0.05 on the full cluster set), and the estimate is sensitive to library versions. The wording "no difference" is withdrawn.

### 7.8.3 The held-out tariff-shift gain (+2.13 pp) is driven by one domain

| LODO_TariffShift (EWMA-PM − None, pp) | Committed = pinned re-run | Current-env re-run |
| :--- | ---: | ---: |
| Mean over 14 domains | `+2.1273` (95% CI `[−1.20, +7.51]`) | `+1.8373` |
| Median over 14 domains | `−0.1091` | `−0.42` |
| Wins | 6/14 (Wilcoxon `p = 0.426`) | 5/14 |
| `kandk` alone | `+33.41` | `+28.06` |
| **Mean / median without `kandk`** | **`−0.2788` / `−0.1309`** (5/13 positive) | `−0.18` / `−0.478` |
| Family means: LLMRouterBench / xRouteBench | `+5.5604` / `−0.4474` | `+5.43` / `−0.858` |
| Leave-one-domain-out range of the mean | `[−0.2788, +2.7843]` | `[−0.18, +2.35]` |
| Leave-one-family-out range | `[−0.4474, +5.5604]` | — |

The in-distribution shift result is more robust, although `kandk` still dominates its mean. For ID_TariffShift, the mean is `+2.4432`, the median `+0.8377`, with 14/14 positive and 95% CI `[0.780, 4.988]`. Without `kandk` the mean is `+1.3663` (13/13 positive). In the current environment the mean is `+2.3364` (11/14).

**Corrected claim.** Under a simulated in-distribution tariff shift, EWMA-PM helps (median `+0.84 pp`, all 14 domains positive). On held-out domains, the `+2.13 pp` average comes almost entirely from `kandk`. The typical held-out domain shows no gain: the median is `−0.11 pp`, and the mean without `kandk` is `−0.28 pp`.

### 7.8.4 Reproduction and data-independence wording

- **"Bit-for-bit / byte-for-bit / clean-room / independent reproduction" is withdrawn.** All re-runs were done by the author, using the same code and the same data pipeline. The re-runs show that results are deterministic in a fixed environment (pinned environment: Suite 5 matches 700/700 rows with max |Δ| = 0, and the X4v2 E3 statistics are identical). They are not independent replications. In newer library versions, learned-predictor results drift (for example, 39% of X4v2 curve rows are identical, and the max |Δ| is `0.579 pp`).
- **"Blind", "blind prospective", "strictly blind" and "virgin" are withdrawn** for FusionBench, AutoBench and the holdout splits. These data were acquired later and are prompt-disjoint, but they were processed by the same pipeline, and the same author made the design choices. They are now described as *later-acquired (same pipeline, not blind)* and *previously unused split*.
- **Dataset hashes.** On re-acquisition, **4 of 8** registry files match byte-for-byte (the four AutoBench files). The other four (SPROUT, RouterBench 0-shot, RouterBench 5-shot, FusionBench) match on row counts (`43,288` / `36,497` / `36,511` / `6,286`) and on content, but not on SHA-256, because the rebuilt Parquet files are re-serialised. For FusionBench, the upstream raw shard SHA-256 matches the registry exactly. A rebuild with pyarrow 11 has the same byte size as the committed file (`2,849,221` bytes) but a different SHA-256. Rebuilds with pyarrow 11 and pyarrow 19 give identical DataFrames.
- **Acquisition scripts no longer overwrite the committed registry.** `data/acquisition/download_verify.py` and `rescue/acquire_external_benchmarks.py` now verify against `state/dataset_registry.json`, which is read-only. They write observed hashes to `state/dataset_registry.local.json` (git-ignored), and update the committed registry only when called with `--update-registry`. Tests: `tests/test_registry_verify.py`.

### 7.8.5 The X5v2 "hard stop" is a hindsight-admission diagnostic; new ex-ante cap

The X5v2 hard-stop arm decided whether to admit a call **after seeing that call's realised bill** (`spent + c_t > B_total`). This is not deployable. It is relabelled a *hindsight-admission diagnostic*: it never overruns, by construction. The committed X5v2 also reported "bf = 0.30" while computing `(b(0.20) + b(0.35)) / 2`. On the linear budget grid this equals `b(0.275)`, which the new script checks with an assertion. Both values are now reported, with labels.

The new deployable rule is `src/routing/ex_ante_cap.py`. For each arm it computes a pre-call upper bound, `ĉ_eff × u`, where `u` is a validation-set quantile (q95, q99 or max) of `c_true / ĉ`, floored at 1. An arm is admitted only if that bound fits the remaining budget. Otherwise the router abstains on that query, and it continues with the next one. The bill is charged after the decision. Results in the pinned environment (`review_fixes_2026-12-09/results/x5_exante_pinned/`), with 45 traces per cell and the exact bf = 0.30:

| Regime | Policy | Quality (pp) | Completion | Traces over budget | Max spend/B |
| :--- | :--- | ---: | ---: | ---: | ---: |
| LODO_Stationary | Hindsight_None (leaky diagnostic) | `64.191` | `97.23%` | 0% (by construction) | `1.000` |
| LODO_Stationary | Hindsight_EWMA (leaky diagnostic) | `63.906` | `97.31%` | 0% | `1.000` |
| LODO_Stationary | **ExAnteCap_max_EWMA** | `65.041` | `99.65%` | **0%** | `1.000` |
| LODO_Stationary | ExAnteCap_q99_EWMA | `64.382` | `98.32%` | 8.9% | `1.074` |
| LODO_Stationary | ExAnteCap_q95_None | `64.503` | `97.66%` | 13.3% | `1.043` |
| ActiveHike5x | Hindsight_EWMA (leaky diagnostic) | `62.148` | `96.05%` | 0% | `1.000` |
| ActiveHike5x | **ExAnteCap_max_EWMA** | `63.249` | `97.79%` | **8.9%** | `1.031` |
| ActiveHike5x | ExAnteCap_max_None | `63.034` | `94.55%` | 22.2% | `1.006` |
| ActiveHike5x | ExAnteCap_q99_EWMA | `62.509` | `96.53%` | 20.0% | `1.211` |
| ActiveHike5x (bf = 0.15) | ExAnteCap_max_EWMA | `60.995` | `95.73%` | 6.7% | `1.006` |
| ActiveHike5x (bf = 0.15) | ExAnteCap_q95_None | `56.874` | `83.55%` | 48.9% | `1.008` |

The ex-ante rule's quality is similar to, or slightly higher than, the hindsight diagnostic's, because it skips one query and continues instead of halting. Like every ex-ante rule, though, it can overrun when a call's bill exceeds its pre-call bound, which is the content of Proposition 5. The best rule tested, `max` bound + EWMA calibration, kept overruns to 0–8.9% of traces across all tested budgets. Its worst-case spend was `1.031 B` at bf = 0.30, and `1.094 B` over all budgets (LODO_Stationary, bf = 0.15). **No tested ex-ante rule guarantees spend ≤ B.** A strict guarantee needs provider-side `max_tokens` limits or prepaid hard stops.

Two caveats apply. First, the new script re-implements the X5v2 traces, and its hindsight numbers do **not** exactly reproduce the committed X5v2 hard-stop values. For example, for LODO_Stationary None at legacy bf (0.275), committed is `63.589` and the re-run is `63.973` (pinned) / `63.194` (current env). Second, the soft "pathwise hard-cap reserve guard" used in Chapters 4–5 is an ex-ante soft guard, not a hard cap, and it is now named that way.

### 7.8.6 Offline LP oracle (Table 5.1) re-verified

All 900 main-LODO streams were rebuilt. Each one's offline LP was solved exactly with HiGHS (`review_fixes_2026-12-09/scripts/run_lp_oracle_repair.py`). The results:

- **Quality was correct.** The legacy dual-based oracle quality equals the exact LP optimum on every stream (max |Δ| = 0): SPROUT `0.9827`, RouterBench `0.8793`. All **900/900** exact LPs are feasible and optimal, with **0 infeasible**.
- **The B/b column was not a measured optimal spend.** When the budget binds, `solve_offline_lp_oracle` (`src/routing/policies.py`) returns `cost = target_b` by assertion. When it does not bind, it returns the cost of the per-query argmax-quality choice. Neither value is the measured spend of a minimum-cost optimal solution. Together these produced `B/b = 1.000` (SPROUT) and `0.822` (RouterBench). The measured minimum-cost optimal spend is `B/b = 0.599` (SPROUT, mean) and `0.509` (RouterBench), with a maximum of `1.000` on both.
- **The legacy primal at λ\* overspends.** Taking the per-query argmax at the dual price λ\* and ignoring fractional tie-splitting gives mean spend/B `4.709` (SPROUT; max `11.57`; 417/450 streams above 1.00005) and `1.047` (RouterBench; max `2.328`; 221/450 above 1.00005). This primal is not what Table 5.1 reports, but it must not be used as a feasible oracle.
- **Headroom (pinned environment).** Exact LP − PD-Base is `+18.67 pp` (SPROUT) and `+21.12 pp` (RouterBench). TrueC-PD − PD-Base is `+1.41 pp` and `+0.45 pp`. PD-Base (`0.7960` / `0.6681`) and TrueC-PD (`0.8100` / `0.6726`) reproduce Table 5.1 exactly.
- **The "168/460 over budget" figure refers to a different estimator.** It belongs to the Omega X1 `OfflineLP_TrueCQ` baseline, not to the Table 5.1 oracle. That baseline was repaired separately and is now 444 feasible / 16 infeasible (`PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/.../x1_repair_summary.json`). Table 5.1 never used it.

### 7.8.7 Citation correction

The earlier reference, to an arXiv listing that arXiv withdrew on 2026-04-14 as a duplicate of arXiv:2604.08075, has been removed. The thesis now cites arXiv:2604.08075: Liu, He, Liu, Luo, Zhang and Chen, *Dual-Pool Token-Budget Routing for Cost-Efficient and Reliable LLM Serving*, 2026. The authors and title were checked against the arXiv abstract page. ParetoBandit (arXiv:2604.00136, [14]) is differentiated in §2.4. It already provides closed-loop dollar-budget pacing and adaptation to price changes. This thesis does not claim those as new. The only remaining distinction is the information setting: there are no online quality labels, only the chosen model's bill is observed, and the effect of per-model bill calibration on top of pacing is measured at matched realised spend.

