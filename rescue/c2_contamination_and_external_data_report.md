# Critical Issue C2 Forensic Report: Dev-vs-Confirmatory Contamination Audit & Untouched External Benchmark Feasibility

**Auditor:** Specialist Agent R02 (Dev/Eval Contamination Auditor & Untouched External Benchmark Scout)  
**Audit Date:** 2026-11-26  
**Workspace:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/`  
**Scope:** Section 06 — Critical Issue C2 (Adaptive Dev-Eval Reuse Audit, Design-Decision Traceability, Untouched Holdout Inventory, and Live External Benchmark Scouting)

---

## Executive Verdict

1. **Conventional Train/Test Data Leakage: STRICTLY ZERO (`[VERIFIED CLEAN]`).**  
   Within every Leave-One-Domain-Out (LODO) fold of `experiments/scripts/run_main_experiments.py`, exact SHA-256 `prompt_hash` deduplication and runtime assertions (`src/data/loaders.py:223-228`) enforce `0` prompt overlap across `id_train`, `id_val`, `id_test`, and `ood_test`. `PromptFeaturizer` and `ExAnteRoutingPredictors` fit strictly on `id_train`, `lambda_init` calibrates strictly on `id_val`, and `run_bicar_policy` observes strictly post-decision realized dollar cost $c_t$ with zero online quality labels.

2. **Adaptive Development-Evaluation Reuse ("Post-Pilot Dataset Reuse"): CONFIRMED & SEVERE (`[CRITICAL DEFECT]`).**  
   Despite `state/experimental_protocol.json:9` claiming that Stage F dev diagnostics locked SPROUT's official test split and RouterBench's odd-index half, **`run_main_experiments.py` did NOT evaluate on those locked holdouts**. Instead, it ran `make_lodo_splits(..., seed=101)` over the **entire** `SPROUT-o3mini` (`43,012` rows) and `RouterBench-0shot` (`36,481` rows) datasets—re-ingesting **`84.41%–85.19%` of SPROUT `id_test`/`ood_test`** and **`48.76%–50.14%` of RouterBench `id_test`/`ood_test`** directly from the `pilot_bicar_dev.py` dev pools! Worse, `run_stage_f_pilot.py` (OSPR pilot) did **not** restrict to `official_split != "test"` or `[::2]` at all, contaminating `45.69%` of SPROUT `official_split == "test"` (`OpenHermes` + `MuSR`) and `12.19%` of RouterBench `[1::2]` (`ARC-Challenge`, `Winogrande`, `Enterprise-NLP`, `Chinese-Eval`). When both dev scripts are combined, **`91.81%–93.92%` of SPROUT `id_test`**, **`83.82%–100.00%` of SPROUT `ood_test`**, **`54.84%–59.48%` of RouterBench `id_test`**, and **`49.88%–100.00%` of RouterBench `ood_test`** were already exposed during method discovery and hyperparameter engineering.
   - **Mandatory Consequence:** All existing `SPROUT-o3mini` and `RouterBench` LODO/control evaluations (`Suites 1, 2, 3A, 4`) **MUST be reclassified as retrospective / post-pilot benchmark evaluation with frozen hyperparameters**. Every `"pre-registered"` / `"Pre-Registered"` claim across `paper/`, `thesis/`, `synopsis/`, and `state/` **MUST be removed**.

3. **Prospective Rescue IS Immediately Feasible at `$0` API Cost (`< 100 MB` Total):**  
   Live HuggingFace API scouting (`91+` hits, `22` repositories audited) uncovered **three major assets**:
   - **Best-in-Class Untouched External Benchmark — `FusionBench` (`arXiv:2507.10540`):** Freely downloadable (`gated=False`), **`32.76 MB`** via `Wikit/RoutingCompendium` (`FusionBench` split) or **`62.73 MB`** directly from `ulab-ai/FusionBench` (`train` split with raw input/output tokens & prices). Contains **`6,359` unique prompts** with **`0 / 6,359` exact hash OR 200-char prefix overlap** with SPROUT/RouterBench, **20 distinct open-weight LLMs (40 LLM×reasoning configs)**, **14 benchmark domains** (**7 completely unseen**: `trivia_qa`, `natural_qa`, `openbook_qa`, `commonsense_qa`, `squad`, `boolq`, `human_eval`), `0` NaNs, and authentic per-prompt variable dollar costs (`205.3×` span, median cost CV `0.657`).
   - **Critical Forensic Fix on `AutoBench-2026-10` (`0.74 MB`, CC-BY-4.0):** Contrary to our codebase's claim (`run_main_experiments.py:313`, `WR-C1`) that *"upstream AutoBench omits raw prompt text"*, `AutoBench/router-benchmark-2026-10` **DOES ship `questions.csv` (`0.298 MB`, `252/252` full raw prompt texts, 10 DDC domains, 5 skills)** and **`matrix.parquet` (`0.446 MB`, including `input_tokens`, `output_tokens`, `reasoning_tokens`)** with `203/203` complete 20-model prompt alignment and **`0%` dev-script exposure**! Fetching `questions.csv` removes the artificial constant-prior staircase pathology (`WR-C1`).
   - **Clean Internal Holdouts + Verified SPROUT Raw Tokens:** Strictly untouched holdouts (`SPROUT official_split=="test"`: `6,489` rows untouched by `pilot_bicar_dev.py`, `3,524` untouched by both pilots; `RouterBench [1::2]`: `18,240` untouched by `pilot_bicar_dev.py`, `16,017` untouched by both pilots) plus **all 14 models' exact `in_tok__{m}` and `out_tok__{m}` columns already saved locally inside `data/raw/sprout_o3mini_compact.parquet` (`0` NaNs)** enable zero-leakage holdout verification and authentic token-level API repricing tests.

---

## 1. Forensic Dev-vs-Confirmatory Overlap Audit

### 1.1 Exact Dev Pools Accessed Prior to Protocol Freeze (`2026-11-26T15:18:00+05:30`)

Two scripts executed empirical evaluations on `SPROUT-o3mini` and `RouterBench-0shot` before `state/experimental_protocol.json` and `state/hypothesis_registry.json` were frozen:

| Dev Script | File Mtime (`2026-11-26`) | SPROUT-o3mini Pool Used | RouterBench-0shot Pool Used | Locked Holdout Violated? |
|---|---|---|---|---|
| `experiments/scripts/run_stage_f_pilot.py` (Stage F Pilot 1: `OSPR`) | `14:07:27` (output `stage_f_pilot.json` `14:37:19`) | `OpenHermes` + `MuSR` across **all** splits (`19,478 / 43,012 = 45.29%`) | `ARC-Challenge`, `Winogrande`, `Enterprise-NLP`, `Chinese-Eval`, `test` across **all** indices (`4,447 / 36,481 = 12.19%`) | **YES** — touched `2,965 / 6,489` (`45.69%`) of SPROUT `official_split=="test"` (`OpenHermes: 2,858`, `MuSR: 107`) and `2,223 / 18,240` (`12.19%`) of RouterBench odd `[1::2]` (`ARC: 735`, `Wino: 633`, `Ent-NLP: 462`, `Chinese: 391`, `test: 2`). |
| `experiments/scripts/pilot_bicar_dev.py` (Stage F Pilot 2: `BiCaR`) | `15:02:57` | `official_splits != "test"` across **all 6 domains** (`36,523 / 43,012 = 84.91%`; `train: 30,096` + `val: 6,427`) | Even rows `rb0[::2]` across **all domains** (`18,241 / 36,481 = 50.00%`) | Locked SPROUT `test` (`6,489`) and RB odd (`18,240`), **but exposed 5/5 SPROUT OOD domains & 4/5 RB OOD domains (`MMLU` exposed as ID)**! |
| **Union of Both Dev Scripts** | Before `15:18:00` freeze | **`39,488 / 43,012` (`91.81%`)** | **`20,464 / 36,481` (`56.09%`)** | Leaves `3,524` SPROUT rows (`8.19%`) and `16,017` RouterBench rows (`43.91%`) untouched by **both** scripts. |

> **Subtle Deduplication Detail Verified on `SPROUT-o3mini`:** Raw `sprout_o3mini_compact.parquet` has `43,288` rows (`train: 30,301`, `validation: 6,493`, `test: 6,494`), with `58` upstream cross-split prompt hashes shared between `test` and `train/validation` plus `5` within-test duplicate hashes. Because `download_verify.py` sorted shard filenames alphabetically (`test-*` before `train-*` and `validation-*`), `drop_duplicates(subset=["prompt_hash"], keep="first")` in `src/data/loaders.py:88` retained the `test` copy (`6,489` unique test hashes) and dropped the overlapping copies from `train/validation`. Consequently, `sp_dev` (`official_splits != "test"`) and `sp_test` (`official_splits == "test"`) have **exact `0` prompt-hash overlap** inside `pilot_bicar_dev.py`.

---

### 1.2 Exact Row-Level Overlap with `run_main_experiments.py` (`split_seed=101`)

All counts below were computed directly by reproducing `make_lodo_splits` and `pilot_bicar_dev.py`'s exact RNG stream draws via read-only Python against `data/raw/*.parquet`.

#### Table 1A — Suite 1 (`SPROUT-o3mini`, `N = 43,012` deduplicated, `split_seed = 101`)

| OOD Domain | Main `id_test` $n$ | In `sp_dev` (`pilot_bicar_dev`) | In `pilot_bicar_dev` `te_id` | In `pilot_bicar_dev` `stream_id` | In **ANY** Pilot (`sp_dev` $\cup$ Pilot 1) | Main `ood_test` $n$ | In `sp_dev` (`pilot_bicar_dev`) | In `pilot_bicar_dev` `stream_oo` | In **ANY** Pilot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RAGBench`** | 8,270 | **7,030 (85.01%)** | 1,387 (16.77%) | 172 (2.08%) | **7,593 (91.81%)** | 1,662 | **1,409 (84.78%)** | 600 (36.10%) | **1,409 (84.78%)** |
| **`MMLU-Pro`** | 6,254 | **5,279 (84.41%)** | 1,099 (17.57%) | 178 (2.85%) | **5,874 (93.92%)** | 11,745 | **10,006 (85.19%)** | 600 (5.11%) | **10,006 (85.19%)** |
| **`GPQA`** | 8,507 | **7,234 (85.04%)** | 1,469 (17.27%) | 182 (2.14%) | **7,830 (92.04%)** | 476 | **399 (83.82%)** | 313 (65.76%) | **399 (83.82%)** |
| **`MuSR`** | 8,457 | **7,191 (85.03%)** | 1,433 (16.94%) | 178 (2.10%) | **7,767 (91.84%)** | 730 | **623 (85.34%)** | 600 (82.19%) | **730 (100.00%)** |
| **`MATH`** | 6,672 | **5,656 (84.77%)** | 1,147 (17.19%) | 192 (2.88%) | **6,218 (93.20%)** | 9,651 | **8,196 (84.92%)** | 600 (6.22%) | **8,196 (84.92%)** |

#### Table 1B — Suite 2 (`RouterBench-0shot`, `N = 36,481` deduplicated, `split_seed = 101`)

| OOD Domain | Main `id_test` $n$ | In `rb_dev` (`rb0[::2]`) | In `pilot_bicar_dev` `te_id` | In `pilot_bicar_dev` `stream_id` | In **ANY** Pilot (`rb_dev` $\cup$ Pilot 1) | Main `ood_test` $n$ | In `rb_dev` (`rb0[::2]`) | In `pilot_bicar_dev` `stream_oo` | In **ANY** Pilot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MBPP`** | 7,211 | **3,516 (48.76%)** | 687 (9.53%) | 196 (2.72%) | **3,977 (55.15%)** | 425 | **212 (49.88%)** | 198 (46.59%) | **212 (49.88%)** |
| **`Chinese-Eval`** | 7,140 | **3,566 (49.94%)** | 731 (10.24%) | 182 (2.55%) | **3,955 (55.39%)** | 782 | **391 (50.00%)** | 313 (40.03%) | **782 (100.00%)** |
| **`GSM8K`** | 5,806 | **2,911 (50.14%)** | 572 (9.85%) | 154 (2.65%) | **3,327 (57.30%)** | 7,450 | **3,725 (50.00%)** | 600 (8.05%) | **3,725 (50.00%)** |
| **`Enterprise-NLP`** | 7,111 | **3,536 (49.73%)** | 717 (10.08%) | 190 (2.67%) | **3,900 (54.84%)** | 925 | **463 (50.05%)** | 341 (36.86%) | **925 (100.00%)** |
| **`MMLU`** | 4,489 | **2,243 (49.97%)** | *N/A (not OOD)* | *N/A* | **2,670 (59.48%)** | 14,037 | **7,019 (50.00%)** *(used as ID in all 4 RB pilots)* | *N/A (ID)* | **7,019 (50.00%)** |

#### Table 1C — Suites 3, 4, and War Room 3-Split Stability (`split_seed in {101, 202, 303}`)

| Suite / Benchmark | Evaluation Pool | Exact Overlap with `pilot_bicar_dev` | Exact Overlap with **ANY** Pilot | Interpretation |
|---|---|---:|---:|---|
| **Suite 3A: SPROUT Price Shocks** | `sp_folds["RAGBench"]["id_test"]` (`8,270`) | `7,030 / 8,270` (**85.01%**) | `7,593 / 8,270` (**91.81%**) | Same prompt pool, though `3×/5×` price shock is a counterfactual intervention (note `5×` shock was also piloted in Stage F per `experimental_protocol.json:8`). |
| **Suite 3A: RouterBench Price Shocks** | `rb_folds["MBPP"]["id_test"]` (`7,211`) | `3,516 / 7,211` (**48.76%**) | `3,977 / 7,211` (**55.15%**) | Same prompt pool; counterfactual `3×/5×` price shock. |
| **Suite 3B: `AutoBench-2026-10`** | `te_idx` (`102 / 203` complete prompts) | **`0 / 102` (0.00%)** | **`0 / 102` (0.00%)** | **Strictly untouched by both dev scripts**, but handicapped by missing `questions.csv` (see Section 3.3). |
| **Suite 4A: `RouterBench 0-shot -> 5-shot`** | `te_p` (`5,361 / 26,802` aligned pairs) | `2,667 / 5,361` (**49.75%**) | `2,960 / 5,361` (**55.21%**) | `0-shot -> 5-shot` control was also pre-checked in Stage F dev (`experimental_protocol.json:8`). |
| **War Room 3-Split Stability (`seed=202, 303`)** | SPROUT `RAGBench` / RB `MBPP` `id_test` | `84.91% / 84.20%` (SPROUT); `49.81% / 50.71%` (RB) | `~92%` (SPROUT); `~55%` (RB) | **Re-seeding `make_lodo_splits` on the full dataset does NOT fix dev-eval pool reuse!** |

---

### 1.3 Complete Audit Trail of Design Decisions Informed by Dev Data

Every major architectural and hyperparameter choice frozen at `15:18:00` (`state/experimental_protocol.json`, `state/decision_log.jsonl`) is directly traceable to empirical outcomes observed on those overlapping SPROUT/RouterBench dev pools:

| # | Design Decision | Dev-Data Trigger & Exact Artifact Evidence | Impact on Generalization Claims |
|---|---|---|---|
| **(a)** | **Pivoting from `OSPR` (and Upper-Convex-Hull pruning) to `BiCaR`** | `run_stage_f_pilot.py` (`14:07:27`) + `stage_f_pilot.json` (`14:37:19`) showed `ood_overspend_ratio = 0.28×–0.74×` on `MuSR`/`ARC-Challenge`; expanded 9/11-domain LODO dev sweep falsified `OSPR` on 6/9 domains (`MBPP -11.0%`, `GPQA -3.8%`, `RAGBench -2.3%`, `Enterprise-NLP -1.3%`, `MMLU-Pro -0.7%`, `MATH -0.6%`) and UCH pruning (`-18.9%` on `MBPP`). The 11-domain regret waterfall on the same benchmarks revealed heterogeneous cost-shift ratios `0.29×–6.94×` $\to$ **Decision `D05` (`15:05:00`)** pivoted to `BiCaR` (`state/decision_log.jsonl:5`, `state/experimental_protocol.json:7-8`). | The *problem formulation* and *method family* (`BiCaR`) were selected specifically because they solved the dominant regret source on these exact SPROUT/RouterBench domains. Honest negative preservation of `OSPR` is a scientific strength, **provided** SPROUT/RouterBench are not subsequently framed as an independent pre-registered confirmation! |
| **(b)** | **Adding `non_ascii_ratio` & pruning per-model features to `pm_cols=(3,)` after observing `Chinese-Eval`** | `pilot_bicar_dev.py:22-49` (`15:02:57`) explicitly added `non_ascii / L` at column index `3` with the comment `"including non-ASCII/CJK ratio (captures tokenizer cost shifts!)"` while evaluating `Chinese-Eval` (`line 176`). Initially `pilot_bicar_dev.py:74` used `pm = min(p, 11)` (intercept + all 10 surface cues). Between `15:02:57` and `15:18:00` (`D08` at `15:21:00`), the per-model residual subspace was hand-narrowed to **`pm = 2` (`intercept + col 3 = non_ascii_ratio`)** (`src/routing/bicar.py:86`, `state/experimental_protocol.json:16`, `experiments/configurations/frozen_config.yaml:26`). | Selecting column `3` (`non_ascii_ratio`) as the *sole* non-intercept per-model covariate is a clear domain-informed inductive bias directly motivated by `Chinese-Eval`'s CJK tokenizer shift. Its out-of-sample benefit on non-CJK benchmarks (e.g., `FusionBench`) must be validated prospectively (where `non_ascii_ratio` is largely dormant and only the per-model intercept + 18-dim shared context operate). |
| **(c)** | **Replacing naive forgetting-factor RLS with Bounded-Gram Ridge (`reg_sh=30.0`, `reg_m=15.0`) + ancillary tuning** | `pilot_bicar_dev.py:61-63, 130-143` used naive RLS (`forgetting=0.996`, `p_reg_shared=0.25`, `p_reg_model=0.40`, `clip_y=4.0`, `clip_corr=[-3.5, 3.5]`, `svd_dim=32`, `max_features=8000`). **Decision `D06` (`15:15:00`)** replaced RLS with Bounded-Gram Ridge (`src/routing/bicar.py:77-85`) and set `reg_sh=30.0`, `reg_m=15.0`, `gamma_sh=0.992`, `gamma_m=0.985`, `clip_y=3.0`, `clip_corr=[-2.2, 2.5]`, `resolve_every=5`, `svd_dim=48`, `max_features=10000`, plus removed asymmetric dual clipping (`[-1, 4]`). Note also that `src/routing/bicar.py` (`15:55:45`) and `run_main_experiments.py` (`15:43:12`) received pre-run fixes (`N-1..N-3` + `Psi` precomputation / `2×2` Cramer algebraic optimization) before final Suite 1–4 CSV generation (`16:18:34`). | While Bounded-Gram stability itself is theoretically grounded (Theorem 3) and `ablations_robustness.json` Suite B3 confirms `27/27` (`100%`) positive sensitivity across the `(reg_sh, reg_m, gamma_m)` grid on MBPP (`+1.44` to `+2.09 pp`) and RAGBench (`+0.10` to `+0.58 pp`), the exact default tuple `(30.0, 15.0, 0.992, 0.985)` was engineered post-pilot rather than pre-registered blind. |
| **(d)** | **Tuning dual pacer learning rate `eta=0.02` (`ema_eta=0.05`)** | `run_stage_f_pilot.py:121-123` (`14:07:27`) initially used `eta=0.25` for `pd_base` and `ema`, and `eta=0.15` for `pathwise`. In `stage_f_pilot.json` (`14:37:19`), `eta=0.25` triggered severe dual overshooting (`pd_base_lam = 1,062.2` vs `static_lam = 9.4` on SPROUT `MuSR` ID-only, dropping accuracy `0.8906 -> 0.8519`; `pd_base_lam = 2,994.7` vs `static_lam = 197.2` on RouterBench `ARC-Challenge` ID-only, dropping `0.6450 -> 0.5694`). Immediately afterward, `pilot_bicar_dev.py:60, 151, 229-231` lowered `eta` by `12.5×` to **`eta=0.02`** (`pd_base`/`pathwise`) and **`eta=0.05`** (`ema`), subsequently frozen in `experimental_protocol.json:25-30`. | Notably, tuning `eta=0.02` **helped the baseline pacers (`PD-Base`, `EMA`, `Pathwise`) symmetrically**—and in fact Suite B2 (`ablations_robustness.json`) shows `BiCaR` gains over `PD-Base` are even *larger* on SPROUT at `eta=0.08–0.25` (`+0.80` to `+0.98 pp` on RAGBench) and *larger* on MBPP at `eta=0.005` (`+3.32 pp` vs `+1.27 pp` at `0.02`, reversing to `-1.27 pp` at `0.08`). Still, choosing `eta=0.02` from Stage F dev observations confirms adaptive protocol refinement. |

---

### 1.4 Conceptual Distinction & Exact Manuscript Remediation Required

| Error Mechanism | Status in `omega_absolute/` | Scientific Meaning |
|---|---|---|
| **Conventional Train/Test Leakage** (target/feature/prompt leakage between `id_train`/`id_val` and `id_test`/`ood_test`) | **ZERO — Verified Clean** | Predictors, scalers, $\lambda_0$, and online calibrator weights never memorize test prompts, never leak test costs pre-call, and never read online quality labels. |
| **Adaptive Dev-Eval Reuse** (reusing `50%–85%` of dev-pilot prompts inside the primary evaluation pools after choosing method, features, and defaults on dev) | **CONFIRMED — Critical Issue C2** | Violates the strict definition of *prospective* / *pre-registered confirmatory* testing. Even with frozen post-pilot defaults, SPROUT and RouterBench main suites represent **retrospective post-pilot benchmark evaluation**. |

**Exact locations where `"pre-registered"` / `"confirmatory isolation"` phrasing must be corrected (read-only audit; files untouched by R02):**
- `state/experimental_protocol.json:9` (claims locked test/odd holdouts while running full benchmarks), `state/decision_log.jsonl:7`
- `paper/research_paper.tex:67, 568, 586` & `paper/research_paper.md:383` (`"pre-registered"`, `"confirmatory"`)
- `thesis/mtech_thesis.md:78, 120, 171, 248, 831, 855, 877, 920, 943, 963, 998, 1149, 1151, 1153`
- `synopsis/research_synopsis.md:46, 53`

---

## 2. Strictly Untouched Holdout Slices Inside Existing Benchmarks

### 2.1 `SPROUT-o3mini` (`official_split == "test"`) & Verified Raw Token Availability

| Slice Definition | Total Rows | `OpenHermes` | `MMLU-Pro` | `MATH` | `RAGBench` | `MuSR` | `GPQA` | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Full Deduplicated `SPROUT-o3mini`** | **43,012** | 18,748 | 11,745 | 9,651 | 1,662 | 730 | 476 | `276` duplicate prompts dropped from `43,288` raw |
| **Untouched by `pilot_bicar_dev.py` (`official_split == "test"`)** | **6,489** *(15.09%)* | 2,858 | 1,739 | 1,455 | 253 | 107 | 77 | `0` prompt-hash overlap with `sp_dev` (`train+val`); `6,494` raw minus `5` within-test duplicates |
| **Untouched by BOTH `pilot_bicar_dev.py` AND `run_stage_f_pilot.py`** | **3,524** *(8.19%)* | **0** *(touched by Pilot 1)* | **1,739** | **1,455** | **253** | **0** *(touched by Pilot 1)* | **77** | Strictly virgin rows never loaded by any dev script |

**Feasibility Assessment of SPROUT Holdout:**
- If ex-ante predictors and $\lambda_0$ are fit strictly on `sp_dev` (`train+val`, excluding the held-out OOD domain) and evaluation streams draw strictly from `official_split == "test"`, all 5 OOD domains remain testable with **`0%` `pilot_bicar_dev.py` overlap**.
- However, `RAGBench` (`253`), `MuSR` (`107`), and `GPQA` (`77`) have small OOD pools inside `official_split == "test"` (so `T=1500, pi_ood=0.40` would oversample `RAGBench 2.37×`, `MuSR 5.61×`, `GPQA 7.79×`; using shorter `T=600` or restricting strict zero-resampling evaluation to `MMLU-Pro`/`MATH` + disclosing resampling ratios is required). Moreover, because `OpenHermes` (`2,858`) was used in `run_stage_f_pilot.py`, only the `3,524`-row intersection across `MMLU-Pro`, `MATH`, `RAGBench`, `GPQA` is untouched by *both* pilots.

**Upstream & Local Raw Token Count Verification (`CARROT-LLM-Routing/SPROUT-o3mini`):**
- **Upstream HuggingFace API (`CARROT-LLM-Routing/SPROUT-o3mini`, commit `d803149c1878`, `617.8 MB` total, `gated=False`):** Verified via `datasets-server.huggingface.co/info` that every model column is a struct with exact subfields `['judge_response', 'num_input_tokens', 'num_output_tokens', 'response', 'score']`.
- **Already Present on Local Disk (`data/raw/sprout_o3mini_compact.parquet`, `25.27 MB`, SHA-256 `feae58fb...`):** Confirmed `in_tok__{m}` and `out_tok__{m}` were **already extracted and saved for all 14 LLMs** with **100% finite non-negative values (`0` NaNs)** across all `43,012` deduplicated rows! Selected extremes:
  - `openai-o3-mini`: mean `in_tok = 184.3` (p95 `565`), mean `out_tok = 1,200.8` (p95 `3,444.4`) — confirming hidden reasoning-token inflation.
  - `wxai-llama-3-1-8b/3-2-1b/3-2-3b`: p95 `out_tok = 8,196.0` (hitting the 8k completion cap).
  - `aws-claude-3-5-sonnet-v1`: mean `in_tok = 210.2`, mean `out_tok = 469.2`; `openai-gpt-4o`: mean `in_tok = 185.3`, mean `out_tok = 446.3`.
- **Research Bonus:** Because exact per-prompt `(in_tok, out_tok)` are already local, we can also execute **real historical API price-schedule repricing experiments** (e.g., separate input vs. output rate shifts across OpenAI/Anthropic/AWS) at zero extra download cost!

---

### 2.2 `RouterBench-0shot` (Odd Indices `[1::2]`)

| Slice Definition | Total Rows | `MMLU` | `HellaSwag` | `GSM8K` | `ARC-Ch.` | `Wino.` | `Ent.-NLP` | `Chinese` | `MBPP` | `MT-Bench` | `test` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Deduplicated `RouterBench-0shot`** | **36,481** | 14,037 | 10,042 | 7,450 | 1,470 | 1,267 | 925 | 782 | 425 | 80 | 3 |
| **Untouched by `pilot_bicar_dev.py` (`[1::2]`)** | **18,240** *(50.00%)* | 7,018 | 5,021 | 3,725 | 735 | 633 | 462 | 391 | 213 | 40 | 2 |
| **Untouched by BOTH Pilots** | **16,017** *(43.91%)* | **7,018** | **5,021** | **3,725** | **0** | **0** | **0** | **0** | **213** | **40** | **0** |

**Feasibility Assessment of RouterBench Holdout:**
- Fitting ex-ante predictors & $\lambda_0$ strictly on `rb_dev = rb0[::2]` (excluding the OOD domain) and evaluating strictly on `rb0[1::2]` provides a clean **`18,240`-row (`50.00%`) holdout** untouched by `pilot_bicar_dev.py`.
- Crucially, **`MMLU` (`7,018`), `HellaSwag` (`5,021`), `GSM8K` (`3,725`), and `MBPP` (`213`)** odd indices (`16,017` rows total including `MT-Bench: 40`) were **never touched by either `pilot_bicar_dev.py` OR `run_stage_f_pilot.py`**! (For `MBPP` odd `213`, `T=1500, pi_ood=0.40` implies `2.82×` oversampling, or `T=500` avoids oversampling altogether.)

---

## 3. Live HuggingFace API External Multi-LLM Routing Benchmark Audit

We queried `https://huggingface.co/api/datasets` across `30` search terms and `10` research organizations (`91+` unique hits) and inspected the file manifests, byte sizes, schemas, README cards, and data distributions of **`22` candidate repositories** against the strict acceptance criteria: **(1) raw prompt text, (2) per-model quality scores across $\ge 5$ LLMs, (3) real per-prompt per-model dollar costs OR token counts, (4) freely downloadable (`gated=False`, `< 100 MB`), and (5) strictly untouched during dev.**

### 3.1 Master Feasibility Matrix of Audited External Datasets

| Candidate Repository (HF Commit SHA) | Download Size | Gated? | Prompts ($N$) | Models ($M$) | Raw Prompt Text? | Per-Model Quality? | Real Variable Cost / Tokens? | Overlap w/ SPROUT & RB | Verdict |
|---|---:|:---:|---:|---:|:---:|:---:|:---:|---|---|
| **`Wikit/RoutingCompendium` (`FusionBench` split)** (`bbe06878` + `9f1e1c06`) / **`ulab-ai/FusionBench`** (`3ccab482`, `train` split) | **`32.76 MB`** *(compact)* / **`62.73 MB`** *(raw w/ tokens)* | No | **6,359** *(compact)* / ~6,398 *(raw)* | **20 LLMs** *(40 LLM×think configs)* | **YES** (14 domains, 7 unseen!) | **YES** (`[0,1]`, `0` NaNs) | **YES** (`$1.6\text{e-}6$–`$0.016`, `205×` span, CV `0.39–0.85`; raw adds `in/out_tokens`) | **`0 / 6,359` exact & prefix-200 overlap** | **TIER-1 RECOMMENDED (Primary Prospective Benchmark!)** |
| **`AutoBench/router-benchmark-2026-10`** (`fd62968b`, **incl. `questions.csv` + `matrix.parquet`**) | **`0.74 MB`** *(missing files)* / `1.58 MB` *(all)* | No (CC-BY-4.0) | **203** complete *(of 252)* | **20 Oct-2026 LLMs** | **YES!** (`questions.csv`, median 837 chars, 10 DDC domains) | **YES** (`0–5` 10-judge) | **YES** (`$2.2\text{e-}4$–`$0.793`, `352×` span, CV `0.82–1.94`, + `in/out/reasoning_tokens`) | **`0%` dev overlap** | **TIER-2 RESCUE (Fixes `WR-C1`! Companion Contextual 2026 Stress Test)** |
| **`experiential-labs/wmo-routerbench-ours9`** (`a216fff0`, `matrix.json`) | **`13.13 MB`** | No (Apache-2.0) | **1,178** complete *(of 1,199)* | **9 July-2026 LLMs** | **YES** (`task`) | **YES** (`reward` binary) | **YES** (`$1.5\text{e-}4$–`$0.0036`, `24×` span, `0` zeros, + `in/out_tokens`) | **Prompts 100% from RB** (`608` even / `591` odd); models/costs 100% new | **TIER-3 OPTIONAL (New 2026 models, but RB prompt overlap; only 591 odd prompts)** |
| `Wikit/RoutingCompendium` (`OpenSWETraces_3di`) | `11.77 MB` | No | 6,838 | 19 configs | **NO** (48-char task IDs) | YES | **NO — `cost CV = 0.000`** (flat constant `$` per model) | 0% | **DISQUALIFIED** (No real prompt text; constant per-model cost) |
| `Wikit/RoutingCompendium` (`R2Bench2D`) | `314.13 MB` | No | 30,775 | 80 (10×8 tok) | YES | YES | YES (variable output-token cost) | Partial upstream math/QA | **OVER SIZE CAP** (`> 100 MB`; viable only if cap lifted) |
| `JiaqiXue/R2-Bench` (`1b623464`) | `25,300 MB` | No (MIT) | 30,968 | 10 LLMs×16 | YES | YES | YES (`actual_token_count`) | Partial | **DISQUALIFIED** (`25.3 GB >> 100 MB`) |
| `NPULH/LLMRouterBench` (`b95870f9`) | `1,283.5 MB` | No | >400k inst. | 33 LLMs | YES | YES | YES | Partial | **DISQUALIFIED** (`1.28 GB >> 100 MB` monolithic tarball) |
| `jaycentg/prompt-response-llmrouterbench` | `5,523.6 MB` | No | 530k rows | Multi | YES | YES | YES (`Cost`, `Tokens`) | Partial | **DISQUALIFIED** (`5.52 GB >> 100 MB`) |
| `Newbeing/PACE-LLMRouterBench` (`274ce7b1`) | `680.8 MB` | No (MIT) | 13,292+ | 5 LLMs | YES | YES | **NO** (completion strings only; no cost/token cols) | Partial | **DISQUALIFIED** (`681 MB`, no cost cols) |
| `Lurume/llm-routing-response-bank` (`547beb31`) | `5,568.5 MB` | No (custom) | 13,315 | 5 LLMs (2026) | Partial (`gpqa` withheld) | YES | YES (`official_usd`, `reasoning_tokens`) | Partial (`mmlu_pro`, `gpqa`) | **DISQUALIFIED** (`5.57 GB >> 100 MB`: `tasks_eval` 4.1 GB + `responses_eval` 942 MB) |
| `linggm/RouterEval` (`0ee4de26`) | `400,643 MB` | No (MIT) | 12 benchmarks | 8,500+ LLMs | YES (53k zips) | YES | **NO** (correctness only) | Partial | **DISQUALIFIED** (`400 GB`, no billing) |
| `RZ412/EmbedLLM` (`266ae3e1`) | `34,407 MB` | No (Apache) | ~30k | 112 LLMs | YES | YES | **NO** (correctness matrix only; no costs/tokens) | Partial | **DISQUALIFIED** (`34.4 GB`, no billing) |
| `llm-blender/mix-instruct` (`c7f77a4e`) | `1,536.8 MB` | No (MIT) | 110k (5k test) | 11 open LLMs | YES | YES (BART/BLEURT) | **NO** (no cost or token counts) | 0% | **DISQUALIFIED** (`1.54 GB`, no billing) |
| `lablup/routerbench-ko` (`3d8dd458`) | `50.46 MB` (0s) | No (MIT) | 36,497 | 11 LLMs | Translated KO | Copied EN | **NO — README confirms English scores & costs unchanged** | **100% RouterBench** | **DISQUALIFIED** (Same scores/costs as RB; not new billing) |
| `RouteWorks/RouterArena` (`a4a062ce`) / `Nine-by-30k` / `James-Cuda/router-bench` | `4.29 MB` / `2.72 GB` / `775 MB` | No | 8,400 / 310k / 339k | 0 (prompts only) | YES | **NO** | **NO** | N/A | **DISQUALIFIED** (Prompts/answers only; no per-model scores or costs) |
| `AutoBench/AutoBench_Results_20_LLMs` | `13.74 MB` | No (MIT) | 20 LLMs | 20 LLMs | YES | Ranks only | **NO** (duration only; no USD cost or token counts) | 0% | **DISQUALIFIED** (No dollar costs or tokens) |
| `JiaqiXue/mmr-routing-20k` (`dcb8c35f`) | `1,765.9 MB` | No (Apache) | 20k convs | 4 LLMs (`< 5`) | YES | YES | Partial | 0% | **DISQUALIFIED** (`1.77 GB` & only 4 models) |
| `AgentsSci/EMNLP_Cost-Aware-Protocol-Routing` / `ai-mitra` / `DevQuasar` / `MariaOnyshchuk` | `0.17–20.7 MB` | No | Various | N/A | Varies | **NO** (labels/protocols) | **NO** | N/A | **DISQUALIFIED** (Not multi-LLM `(Q, C)` routing matrices) |

---

### 3.2 Deep Profile of Tier-1 Prospective External Benchmark: `FusionBench` (`arXiv:2507.10540`)

`FusionBench` (Feng et al., *"FusionFactory: Fusing LLM Capabilities with Routing Data"*, `arXiv:2507.10540`, July 2025; harmonized in `Wikit/RoutingCompendium`, EMNLP 2026 Findings `2026.findings-emnlp.2428`) is an **extraordinarily clean, zero-overlap, sub-100 MB prospective testbed** for `BiCaR`:

- **Two Direct Download Options (both `gated=False`, `< 100 MB`):**
  1. **Compact Harmonized Parquet (`32.76 MB` total):**
     - `Wikit/RoutingCompendium-perf/data/FusionBench-00000-of-00001.parquet` (`21.89 MB`, commit `bbe06878c028`)
     - `Wikit/RoutingCompendium-MultiDim-Cost/data/FusionBench-00000-of-00001.parquet` (`10.87 MB`, commit `9f1e1c065e97`)
     - Exact prompt alignment verified (`100%` row-for-row match), `6,359 / 6,359` finite quality scores in `[0, 1]`, `6,359 / 6,359` strictly positive real `total_cost` USD values (`0` NaNs, `0` zero-cost cells).
  2. **Upstream Raw Parquet (`62.73 MB`):**
     - `ulab-ai/FusionBench/train/data-00000-of-00001.parquet` (`62.73 MB`, commit `3ccab4823df6`, `255,920` rows) — includes raw `input_price`, `output_price`, `input_tokens_num`, `output_tokens_num`, `cost`, `performance`, `llm_judge` (enabling exact token-level API repricing shocks in addition to LODO!).
- **Verified Zero Overlap with Existing Benchmarks:**
  - Exact SHA-256 `prompt_hash` overlap: **`0 / 6,359`** with `SPROUT-o3mini`, **`0 / 6,359`** with `RouterBench-0shot`.
  - Normalized 200-character prefix overlap: **`0 / 6,359`** with `SPROUT-o3mini`, **`0 / 6,359`** with `RouterBench-0shot` across all 14 domains!
- **Rich 20-LLM / 40-Config Portfolio:**
  - **20 distinct open-weight LLMs (8B to 671B):** `codegemma-7b`, `deepseek-r1`, `gemma-2-9b-it`, `gemma-7b`, `granite-3.0-8b-instruct`, `granite-34b-code-instruct`, `llama-3.1-70b-instruct`, `llama-3.1-8b-instruct`, `llama-3.1-nemotron-51b-instruct`, `llama-3.3-nemotron-super-49b-v1`, `llama3-70b-instruct`, `llama3-chatqa-1.5-70b`, `llama3-chatqa-1.5-8b`, `mistral-7b-instruct-v0.3`, `mistral-nemo-12b-instruct`, `mixtral-8x22b-instruct-v0.1`, `mixtral-8x7b-instruct-v0.1`, `palmyra-creative-122b`, `qwen2-7b-instruct`, `qwen2.5-7b-instruct` (each evaluated in both default and `_think` thought-template modes = **40 configs**).
  - **Cost & Quality Spread (Base 20 LLMs):** Cheapest mean cost `gemma-2-9b-it` (`$0.000024`), priciest `deepseek-r1` (`$0.005026`, **`205.3×` span**); mean quality spans `0.2738` (`llama3-chatqa-1.5-70b`) to `0.6996` (`llama-3.1-70b-instruct`). Per-model cost CV across prompts ranges from `0.388` to `0.845` (median `0.657`).
- **14 Distinct Domains (7 Brand-New Domains Never Seen in SPROUT or RouterBench):**
  - **7 Completely Unseen Domains (`3,120` rows):** `trivia_qa` (`500`), `natural_qa` (`500`), `openbook_qa` (`500`), `commonsense_qa` (`500`), `squad` (`500`), `boolq` (`500`), `human_eval` (`120`).
  - **7 Diverse Reasoning/Coding/QA Domains (`3,239` rows, zero prompt overlap):** `math` (`504`), `mmlu` (`500`), `arc_challenge` (`500`), `gsm8k` (`500`), `hellaswag` (`500`), `gpqa` (`400`), `mbpp` (`335`).
- **Strict Prospective Purity Preserved:** Agent R02 inspected **only** schema, counts, cost summary statistics, and prompt-hash overlap — **zero predictors, zero pacers, and zero `BiCaR` runs were executed on `FusionBench`**. It remains **100% untouched** for blind prospective execution!

---

### 3.3 Major Forensic Correction on `AutoBench/router-benchmark-2026-10`

Our codebase (`experiments/scripts/run_main_experiments.py:313`, `validation/adversarial_review.md:27`, `thesis/mtech_thesis.md`) asserted that *"upstream AutoBench omits raw prompt text"*, which forced constant-prior (`X_te = zeros`) routing and triggered the `WR-C1` staircase pathology (`Static-Lambda` untouched on `6/8` shock cells; dynamic pacers hitting `$0.658` single-call outliers).

**Live HF API inspection of `AutoBench/router-benchmark-2026-10@fd62968b8c7e` (CC-BY-4.0) proves this assertion was an acquisition omission, NOT an upstream absence:**
- `questions.csv` (`0.298 MB`): Contains **`252 / 252` full raw prompt texts** (`question`, char-length quartiles `427 / 837 / 1,326`, max `6,925`) + `ddc_domain` (10 Dewey Decimal domains) + `intended_skill` (`world_knowledge: 107`, `math_reasoning: 61`, `planning_agentic: 35`, `creative_synthesis: 27`, `coding: 22`) + `difficulty`.
- `matrix.parquet` (`0.446 MB`): Contains `score`, `cost`, `input_tokens`, `output_tokens`, `reasoning_tokens` across all 20 answer models (`203 / 252` complete numeric `(score, cost)` prompts; **`203 / 203` exact `prompt_id` match** to `questions.csv`; `352.5×` cost span from `Gpt-oss-120b` `$0.000220` to `Gpt-5.6-sol` `$0.077406`; per-model cost CV `0.821–1.944`).
- Because `AutoBench-2026-10` had **`0%` exposure in any dev script**, downloading `questions.csv` (`0.30 MB`) immediately upgrades Suite 3B from a degenerate constant-prior stress test into an authentic **contextual** 20-model Oct-2026 validation (while transparently retaining its small-$N$ caveat of `203` prompts).

---

## 4. Recommended Cleanest Prospective Validation Strategy

To resolve Critical Issue C2 completely, honestly, and with **zero** remaining credibility gaps before thesis/paper revision, execute the following **four-pillar rescue plan** using the **exact frozen hyperparameters already locked in `src/routing/bicar.py`** (`ctx_dim=18`, `pm_cols=(3,)`, `gamma_sh=0.992`, `gamma_m=0.985`, `reg_sh=30.0`, `reg_m=15.0`, `eta=0.02`, `resolve_every=5`) with **ZERO further tuning** on any prospective set:

### Pillar 1 — True Blind Prospective External Validation on `FusionBench` (Primary C2 Fix)
1. **Acquire & SHA-256 verify** `Wikit/RoutingCompendium` `FusionBench` (`32.76 MB`; or `ulab-ai/FusionBench/train` `62.73 MB` if also running token-level repricing shocks) under `data/raw/`.
2. **Lock the prospective protocol BEFORE running a single evaluation on `FusionBench`** (e.g., in `state/prospective_protocol.json`), fixing:
   - **Portfolio:** All **20 base LLMs** (primary, directly comparable to 11–14 LLM portfolios) plus optional sensitivity on all **40 LLM×reasoning configs** (`default` + `_think`!).
   - **Prospective LODO Domains (at least 6 diverse domains, emphasizing unseen task types + coding/math/QA):** e.g., `human_eval`+`mbpp` (or `mbpp` separately, `335`), `squad` (`500`, reading comprehension — unseen), `trivia_qa` (`500`, open QA — unseen), `boolq` (`500`, boolean QA — unseen), `math` (`504`, math), `gpqa` (`400`, PhD science — latent CoT boundary check with `deepseek-r1`!).
   - **Multi-split evaluation:** `5` outer LODO split seeds (`split_seed in {101, 202, 303, 404, 505}`) × `5–10` stream seeds (`T = 1000` or `T = 800`, `pi_ood = 0.40`, `mixed_uniform` + `ood_mid_burst`, `budgets_frac = [0.10, 0.20, 0.35]`), reporting **cluster-level uncertainty across splits**, paired Wilcoxon + Holm-Bonferroni, and exact single-pass zero-tuning execution!
   - **Prospective Mid-Stream API Price Shocks on `FusionBench`:** `3×/5×` unannounced price hikes on top mid-tier/frontier arms (e.g., `llama-3.1-70b-instruct`, `deepseek-r1`, `qwen2.5-7b-instruct`).
3. **Commit to publishing the exact outcome verbatim** — positive, null, or negative — with zero post-hoc parameter adjustment!

### Pillar 2 — Clean Zero-Overlap Internal Holdout Verification on `SPROUT` & `RouterBench`
Execute a dedicated **strictly disjoint holdout check** (separate from retrospective full-benchmark Suites 1–2) using frozen defaults:
- **`SPROUT-o3mini` Holdout:** Fit `PromptFeaturizer`, `ExAnteRoutingPredictors`, and `lambda_init` strictly on `sp_dev` (`official_split != "test"`, excluding OOD domain); evaluate online streams **strictly on `official_split == "test"`** (`6,489` rows untouched by `pilot_bicar_dev.py`; explicitly flagging `MMLU-Pro`/`MATH`/`RAGBench`/`GPQA` as `3,524` rows untouched by *both* pilots). Report `T = 600` (or exact resampling factor) so OOD pool reuse is bounded.
- **`RouterBench-0shot` Holdout:** Fit strictly on `rb0[::2]` (excluding OOD domain); evaluate online streams **strictly on `rb0[1::2]`** (`18,240` rows untouched by `pilot_bicar_dev.py`; explicitly highlighting `MBPP`, `GSM8K`, `MMLU` as `100%` untouched by *both* pilots).
- **Goal:** Directly verify whether the retrospective full-benchmark gains replicate quantitatively on the strictly unseen holdout slices, proving empirically whether adaptive dev reuse inflated effect sizes.

### Pillar 3 — Contextual Rescue of `AutoBench-2026-10` (`0.30 MB` `questions.csv`)
- Download `AutoBench/router-benchmark-2026-10/questions.csv` (`0.298 MB`, CC-BY-4.0), SHA-256 verify, and join `203/203` complete prompts with `PromptFeaturizer` + `ExAnteRoutingPredictors` (using `5`-split cross-validation over the 203 prompts to mitigate small-$N$ split variance).
- Retract the inaccurate statement that *"upstream AutoBench omits raw prompt text"*, replace the broken constant-prior `WR-C1` staircase test with genuine contextual routing on 20 Oct-2026 models, and transparently disclose `N = 203` small-sample resampling.

### Pillar 4 — Honest Scientific Reclassification Across All Manuscripts & State Files
1. **Remove `"pre-registered"` / `"Pre-Registered"` everywhere** for `Suites 1–4` on `SPROUT-o3mini` and `RouterBench` (`paper/research_paper.{tex,md}`, `thesis/mtech_thesis.md`, `synopsis/research_synopsis.md`, `state/experimental_protocol.json`, `state/decision_log.jsonl`).
2. **Label experimental tiers with surgical precision:**
   - **Tier A — Retrospective Post-Pilot Benchmarks (Frozen Defaults):** Full-dataset `SPROUT-o3mini` & `RouterBench` Suites 1, 2, 3A, 4 (explicitly disclosing `85%` SPROUT / `50%` RouterBench dev-pool overlap and exact `OSPR -> BiCaR`, `pm_cols=(3,)`, `Bounded-Gram`, and `eta=0.02` lineage).
   - **Tier B — Strict Zero-Overlap Internal Holdout Verification:** `SPROUT official_split=="test"` (`6,489` / `3,524` virgin) & `RouterBench [1::2]` (`18,240` / `16,017` virgin).
   - **Tier C — Strictly Prospective Blind External Validation:** `FusionBench` (`6,359` unseen prompts, `20/40` LLMs, `14` domains incl. `7` unseen) + Contextual `AutoBench-2026-10` (`203` unseen prompts, `20` Oct-2026 LLMs).
3. **Optional High-Value Bonus (Zero Extra Download):** Leverage the verified `in_tok__{m}` / `out_tok__{m}` columns already inside `data/raw/sprout_o3mini_compact.parquet` to test **asymmetric input-vs-output provider pricing revisions** (realistic billing shocks beyond uniform `3×/5×` multipliers).
