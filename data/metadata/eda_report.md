# Exploratory Data Analysis (EDA) Report — Authentic Multi-LLM Routing Benchmarks

**Audit Agent:** Specialist Agent A17 (Data Provenance, EDA & Leakage Auditor)  
**Audit Date:** 2026-11-26  
**Scope:** Direct read-only statistical audit of all 5 local Parquet artifacts in `data/raw/` (`sprout_o3mini_compact.parquet`, `routerbench_0shot_compact.parquet`, `routerbench_5shot_compact.parquet`, `autobench_2026_answers.parquet`, `autobench_2026_decisions.parquet`). Every statistic below is `[OBSERVED]` via direct Python execution on the actual local files unless explicitly tagged `[SOURCED]` or `[INFERRED]`.

---

## 1. Cross-Dataset Integrity & Deduplication Summary

| Metric `[OBSERVED]` | SPROUT-o3mini | RouterBench 0-shot | RouterBench 5-shot | AutoBench-2026-10 (`answers`) | AutoBench-2026-10 (`decisions`) |
|---|---:|---:|---:|---:|---:|
| Raw rows | `43,288` | `36,497` | `36,511` | `5,040` | `7,046` |
| Columns | `64` | `27` | `27` | `8` (all `object` str) | `11` (all `object` str) |
| Models in pool | `14` | `11` | `11` | `20` | `7` router subjects (`28` passes) |
| Unique prompts (raw) | `43,012` | `36,481` | `36,497` | `252` (`prompt_id`) | `252` (`prompt_id`) |
| Duplicate prompts (`prompt_hash`) | `276` | `16` | `14` | `0` (long format `252×20`) | N/A (`28` passes/prompt) |
| Duplicate `sample_id` / `key` | `0` | `0` | **`14`** (all `ARC-Challenge`) | `0` per `(prompt_id, model)` | `0` per `(pass, prompt_id)` |
| NaN / empty score entries | `0` | `0` | `154` (`14`/model; `28` rows) | `107` (`score == ""`) | `755` (`scored == "False"`) |
| NaN / empty cost entries | `0` | `0` | `0` | `0` | `755` (lookup holes) |
| Zero-cost entries (`cost == 0.0`) | `0` | `0` | `0` | `102` (`100` unscored + `2` scored) | N/A |
| Negative-cost entries | `0` | `0` | `0` | `0` | `0` |
| Observed score range | `[0.0, 1.0]` (`21` discrete vals) | `[0.0, 1.0]` | `[0.0, 1.0]` | `[1.1841, 5.0000]` (1–5 rubric) | `[1.1841, 5.0000]` |
| Clean deduplicated rows (`loaders.py`) | `43,012` | `36,481` | `36,469` | `203` complete prompts (`4,060` rows) | `6,291` scored decisions |
| Max-to-min model mean cost ratio | **`118.99x`** | **`72.00x`** | **`57.20x`** | **`352.5x`** | N/A |
| Raw prompt text included? | Yes | Yes | Yes | **No** (omitted upstream) | **No** (omitted upstream) |

### Key Data Quality Findings `[OBSERVED]`

1. **Upstream Cross-Split Duplicate Leakage in SPROUT-o3mini Official Splits:** All `276` duplicate prompts occur strictly within two domains (`RAGBench`: `165` duplicates across `delucionqa` [92], `emanual` [66], `hagrid` [7]; `OpenHermes`: `111` duplicates; `0` cross-domain duplicates). Critically, in SPROUT's upstream official HF splits (`train=30,301`, `validation=6,493`, `test=6,494`), **`53` prompt hashes overlap `train ∩ validation`, `51` overlap `train ∩ test`, and `10` overlap `validation ∩ test`**. Deduplicating by `prompt_hash` before splitting eliminates this leakage completely.
2. **Exact Anatomy of RouterBench 5-shot's `14` Duplicate `sample_id`s (`28` NaN-Split Rows):** All `14` duplicate `sample_id`s reside exclusively in `ARC-Challenge` (`eval_name = 'arc-challenge'`), spanning `28` rows. Each duplicate `sample_id` was split across two rows with *distinct* `prompt_hash` values: `14` rows contain valid scores for `gpt-3.5-turbo-1106` only (`10` NaN scores), while the complementary `14` rows contain `1` NaN score (`gpt-3.5-turbo-1106`) and `10` valid models (`14×10 + 14×1 = 154` NaN entries total; `0` NaN costs). Filtering finite rows (`load_routerbench("5shot")`) removes all `28` broken rows (`n_dropped_nan = 28`), leaving `0` duplicate `sample_id`s, followed by dropping `14` duplicate prompts (`consensus_summary`: 4, `MMLU`: 3, `MBPP`: 2, `abstract2title`: 1, `bias_detection`: 1, `chinese-remainder-theorem`: 1, `chinese_ancient_masterpieces_dynasty`: 1, `chinese_famous_novel`: 1) -> `36,469` clean rows.
3. **RouterBench Residual `test` Domain:** Both RouterBench variants contain `3` rows with `eval_name = "test-match"` (`domain = "test"`, toy completion sanity checks such as `"Once upon a "`). These are excluded from the 5 confirmatory LODO OOD targets.
4. **AutoBench-2026-10 String Encoding & Missingness:** Every column in both AutoBench Parquet files is stored as string dtype (`object`). In `answers.parquet`, `107` rows have `score == ""` and `n_judges == "0"` (of which `100` also have `cost == 0.0`, indicating failed/unscored model calls), plus `2` rows with valid scores and `cost == 0.0` (`102` zero-cost rows total). Complete finite coverage across all 20 models holds for `203 / 252` prompts (`80.6%`).

---

## 2. SPROUT-o3mini Deep EDA (`43,012` Clean Deduplicated Prompts × 14 LLMs)

### 2.1 Per-Model Cost, Heavy-Tail, Token & Quality Profile `[OBSERVED]`

SPROUT exhibits extreme cross-model price dispersion (**`118.99x`** mean cost ratio from `wxai-llama-3-2-3b-instruct` at `0.00006444` USD to `aws-claude-3-5-sonnet-v1` at `0.007668` USD) and severe right-skewed output-token tails, driven by two distinct mechanisms: (i) **`openai-o3-mini` reasoning-token inflation** (`1,200.8` mean output tokens, `7,023.2` p99 output tokens, `0.031055` USD p99 cost = **`7.43x`** its own median cost and **`60.84x`** Llama-3.2-3B's p99 cost, while achieving the highest overall accuracy at `0.9060`), and (ii) **8K-token runaway generation cap hits** (`out_tok >= 8,192`) on smaller Llama/Granite models (up to `7.74%` of queries on `wxai-llama-3-1-8b-instruct` and `5.87%` on `wxai-llama-3-2-3b-instruct`, producing `14.6x–16.9x` p99/median cost ratios).

| Model (14 LLMs) | Mean Score | Mean Cost (USD) | Median Cost (USD) | P95 Cost (USD) | P99 Cost (USD) | Max Cost (USD) | P99 / Med | Mean Out Tok | P99 Out Tok | `>=8192` Out Tok Hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wxai-llama-3-2-3b-instruct` | 0.6314 | 0.000064 | 0.000034 | 0.000498 | 0.000510 | 0.001450 | 15.14x | 853.9 | 8,196 | 2,542 (5.87%) |
| `wxai-llama-3-2-1b-instruct` | 0.4616 | 0.000066 | 0.000035 | 0.000497 | 0.000508 | 0.001473 | 14.55x | 878.8 | 8,196 | 2,572 (5.94%) |
| `wxai-granite-3-2b-instruct-8k-max-tokens` | 0.5536 | 0.000085 | 0.000068 | 0.000148 | 0.000835 | 0.002115 | 12.33x | 574.2 | 8,196 | 561 (1.30%) |
| `wxai-granite-3-8b-instruct-8k-max-tokens` | 0.6592 | 0.000150 | 0.000129 | 0.000256 | 0.000985 | 0.004228 | 7.66x | 478.4 | 1,325 | 214 (0.49%) |
| `wxai-llama-3-1-8b-instruct` | 0.6898 | 0.000243 | 0.000112 | 0.001664 | 0.001704 | 0.003785 | 15.27x | 995.4 | 8,196 | 3,349 (7.74%) |
| `openai-gpt-4o-mini` | 0.8089 | 0.000341 | 0.000319 | 0.000659 | 0.000977 | 0.004990 | 3.07x | 521.5 | 1,429 | 97 (0.22%) |
| `wxai-mixtral-8x7b-instruct-v01` | 0.6168 | 0.000374 | 0.000310 | 0.000722 | 0.001705 | 0.012505 | 5.50x | 403.4 | 1,341 | 65 (0.15%) |
| `wxai-llama-3-3-70b-instruct` | 0.8063 | 0.000551 | 0.000431 | 0.001131 | 0.002382 | 0.016964 | 5.53x | 335.8 | 1,370 | 74 (0.17%) |
| `aws-titan-text-premier-v1` | 0.5801 | 0.000564 | 0.000475 | 0.001292 | 0.002401 | 0.010087 | 5.06x | 309.1 | 1,286 | 0 (0.00%) |
| `wxai-llama-3-1-70b-instruct` | 0.8104 | 0.000717 | 0.000448 | 0.001293 | 0.007555 | 0.016862 | 16.86x | 576.3 | 8,196 | 1,230 (2.84%) |
| `wxai-llama-3-405b-instruct` | 0.7764 | 0.002013 | 0.001575 | 0.003820 | 0.014130 | 0.065695 | 8.97x | 298.9 | 1,198 | 198 (0.46%) |
| `openai-gpt-4o` | 0.8471 | 0.004926 | 0.004385 | 0.009478 | 0.016630 | 0.083460 | 3.79x | 446.3 | 1,331 | 217 (0.50%) |
| **`openai-o3-mini`** | **0.9060** | 0.005486 | 0.004180 | 0.015483 | **0.031055** | 0.042417 | **7.43x** | **1,200.8** | **7,023** | 141 (0.33%) |
| `aws-claude-3-5-sonnet-v1` | 0.8306 | **0.007668** | 0.006249 | 0.014815 | 0.019923 | 0.063732 | 3.19x | 469.2 | 1,181 | 0 (0.00%) |

*Note: Truncation cap hit counts (`>=8192`) are measured across all `43,288` raw rows (`0` zero-input-token rows; `424` zero-output-token rows across `43,288×14 = 606,032` model calls, all with positive input cost so `zero_costs_total = 0`). `openai-o3-mini` vs `wxai-llama-3-2-3b-instruct` mean cost ratio = `85.14x` (p99 ratio = `60.84x`).*

### 2.2 SPROUT-o3mini Per-Domain Cost, Score, Length & Non-ASCII Distributions `[OBSERVED]`

| Domain (6 Domains) | `N` Raw -> Dedup | Query-Mean Cost: Mean / Med / P95 / P99 (USD) | Pool Cost P95 / P99 (USD) | `o3-mini` Cost: Mean / P99 (USD) | Score Span `[Min, Max]` (Best Model) | Max/Min Model Cost Ratio | Prompt Chars: Med / Mean / P95 / P99 | Non-ASCII Ratio: Mean / P95 / `>0%` |
|---|---:|---|---|---|---|---:|---|---|
| **OpenHermes** | 18,859 -> 18,748 | 0.001849 / 0.001938 / 0.003005 / 0.004143 | 0.009732 / 0.014911 | 0.006164 / 0.025847 | `[0.5803, 0.9121]` (`0.3318`, o3-mini) | 230.6x | 168 / 251 / 517 / 2,738 | 0.0009 / 0.0066 / 9.7% |
| **MMLU-Pro** | 11,745 -> 11,745 | 0.001312 / 0.001001 / 0.003146 / 0.005188 | 0.005934 / 0.010904 | 0.005119 / 0.036196 | `[0.2549, 0.8442]` (`0.5893`, o3-mini) | 82.9x | 644 / 818 / 1,923 / 2,640 | 0.0018 / 0.0136 / 19.6% |
| **MATH** | 9,651 -> 9,651 | 0.001564 / 0.001229 / 0.003468 / 0.007086 | 0.007163 / 0.012333 | 0.004520 / 0.031529 | `[0.3369, 0.9890]` (`0.6521`, o3-mini) | 99.6x | 146 / 206 / 575 / 1,033 | 0.0000 / 0.0000 / 0.0% |
| **RAGBench** | 1,827 -> 1,662 | 0.002329 / 0.001308 / 0.008650 / 0.014133 | 0.009520 / 0.026653 | 0.004549 / 0.018500 | `[0.5902, 0.9455]` (`0.3554`, o3-mini) | 77.0x | **3,034 / 7,675 / 32,864 / 63,587** | 0.0011 / 0.0040 / 51.7% |
| **MuSR** | 730 -> 730 | 0.001785 / 0.001768 / 0.002328 / 0.002611 | 0.007353 / 0.008657 | 0.004926 / 0.015406 | `[0.3504, 0.6566]` (`0.3062`, o3-mini) | 99.9x | **4,782 / 4,673 / 6,278 / 7,084** | 0.0007 / 0.0026 / 64.1% |
| **GPQA** | 476 -> 476 | 0.002294 / 0.002081 / 0.004193 / 0.007153 | 0.009148 / 0.023839 | **0.011578 / 0.036334** | `[0.2429, 0.7500]` (`0.5071`, o3-mini) | 124.2x | 600 / 723 / 1,457 / 2,142 | 0.0017 / 0.0097 / 22.5% |

**Structural Mechanism Driving Heterogeneous Cost Shift in SPROUT `[OBSERVED]` -> `[INFERRED]`:**
- **RAGBench** is input-context-dominated (`median 3,034 chars`, `p99 63,587 chars`, `max 87,330 chars`) with short factual answers (`o3-mini` mean output drops to `618.6` tokens vs `1,200.8` overall). Consequently, raw OOD/ID mean cost ratios diverge by **`4.69x`** across models (`0.83x` on `openai-o3-mini` vs `3.89x` on `wxai-mixtral-8x7b-instruct-v01`).
- **GPQA** is reasoning-output-dominated (`median 600 chars`, yet `o3-mini` averages `2,573.2` output tokens and `0.011578` USD/query — `2.13x` its ID cost — overtaking Claude-3.5-Sonnet as the single priciest model!).
- **MMLU-Pro** exhibits the widest raw cross-model cost-shift dispersion (**`9.09x`**: `0.18x` on `aws-titan-text-premier-v1` vs `1.62x` on `wxai-llama-3-2-3b-instruct`, driven by verbosity divergence and 8K-cap hits on small Llama models).
- **MATH** has `0.0%` non-ASCII characters (`max = 0.0`), very short prompts (`median 146 chars`), and the largest quality span (`0.6521`, with `o3-mini` at `0.9890` vs `mixtral-8x7b` at `0.3369`).

---

## 3. RouterBench (0-shot & 5-shot) Deep EDA

### 3.1 Per-Model Cost & Quality Profile (`36,481` Clean 0-shot; `36,469` Clean 5-shot) `[OBSERVED]`

| Model (11 LLMs) | 0-shot Mean Score | 0-shot Mean / Med / P95 / P99 Cost (USD) | 0-shot P99/Med | 5-shot Mean Score | 5-shot Mean / Med / P95 / P99 Cost (USD) |
|---|---:|---|---:|---:|---|
| `mistralai/mistral-7b-chat` | 0.3061 | 0.000046 / 0.000037 / 0.000101 / 0.000125 | 3.39x | 0.4998 | 0.000139 / 0.000131 / 0.000345 / 0.000474 |
| `WizardLM/WizardLM-13B-V1.2` | 0.4311 | 0.000073 / 0.000056 / 0.000177 / 0.000212 | 3.79x | 0.5391 | 0.000213 / 0.000198 / 0.000511 / 0.000678 |
| `mistralai/mixtral-8x7b-chat` | 0.5471 | 0.000135 / 0.000113 / 0.000297 / 0.000358 | 3.18x | 0.6504 | 0.000414 / 0.000392 / 0.001022 / 0.001359 |
| `meta/code-llama-instruct-34b-chat` | 0.2022 | 0.000172 / 0.000140 / 0.000379 / 0.000465 | 3.31x | 0.5041 | 0.000534 / 0.000508 / 0.001322 / 0.001754 |
| `zero-one-ai/Yi-34B-Chat` | 0.6475 | 0.000186 / 0.000148 / 0.000446 / 0.000555 | 3.75x | 0.7152 | 0.000558 / 0.000526 / 0.001362 / 0.001808 |
| `meta/llama-2-70b-chat` | 0.3287 | 0.000203 / 0.000172 / 0.000436 / 0.000533 | 3.10x | 0.6059 | 0.000622 / 0.000589 / 0.001533 / 0.002043 |
| `claude-instant-v1` | 0.5984 | 0.000233 / 0.000152 / 0.000665 / 0.000820 | 5.39x | 0.5899 | 0.000606 / 0.000565 / 0.001370 / 0.001814 |
| `gpt-3.5-turbo-1106` | 0.6193 | 0.000243 / 0.000188 / 0.000603 / 0.000771 | 4.10x | 0.6867 | 0.000709 / 0.000664 / 0.001704 / 0.002264 |
| `claude-v1` | 0.6301 | 0.002145 / 0.001528 / 0.005624 / 0.007098 | 4.65x | 0.6480 | 0.005872 / 0.005424 / 0.013741 / 0.018408 |
| `claude-v2` | 0.6358 | 0.002418 / 0.001560 / 0.006808 / 0.008448 | 5.42x | 0.5116 | 0.006154 / 0.005736 / 0.013704 / 0.018179 |
| **`gpt-4-1106-preview`** | **0.7815** | **0.003292** / 0.001930 / 0.010240 / 0.013460 | **6.97x** | **0.8048** | **0.007944** / 0.007420 / 0.017300 / 0.023506 |

*Max-to-min model mean cost ratio: **`72.00x`** in 0-shot (`gpt-4-1106-preview` vs `mistral-7b-chat`), compressing to **`57.20x`** in 5-shot because 5-shot few-shot context inflation raises input-cost dominance across all models `[OBSERVED]`.*

### 3.2 RouterBench 0-shot Per-Domain Cost, Score, Length & Non-ASCII Profile (`10` Canonical Domains) `[OBSERVED]`

| Canonical Domain | `N` Dedup | Query-Mean Cost: Mean / Med / P95 / P99 (USD) | Pool Cost P95 / P99 (USD) | Score Span `[Min, Max]` (Best) | Max/Min Model Cost Ratio | Prompt Chars: Med / Mean / P95 / P99 | Non-ASCII Ratio: Mean / Med / P95 / `>10%` |
|---|---:|---|---|---|---:|---|---|
| **MMLU** | 14,037 | 0.000407 / 0.000313 / 0.000981 / 0.001419 | 0.001608 / 0.003280 | `[0.0048, 0.8119]` (`0.8070`, GPT-4) | 50.6x | 451 / 611 / 1,633 / 2,328 | 0.0006 / 0.0000 / 0.0033 / 0.0% |
| **HellaSwag** | 10,042 | 0.000612 / 0.000696 / 0.000847 / 0.000894 | 0.002448 / 0.002870 | `[0.2082, 0.8396]` (`0.6313`, GPT-4) | 50.5x | 1,017 / 902 / 1,304 / 1,408 | 0.0000 / 0.0000 / 0.0000 / 0.0% |
| **GSM8K** | 7,450 | 0.002027 / 0.001981 / 0.002751 / 0.003173 | 0.008264 / 0.011340 | `[0.4115, 0.6626]` (`0.2511`, Claude-v2) | 91.8x | 1,129 / 1,146 / 1,325 / 1,438 | 0.0001 / 0.0000 / 0.0000 / 0.0% |
| **ARC-Challenge** | 1,470 | 0.000259 / 0.000251 / 0.000379 / 0.000468 | 0.000968 / 0.001250 | `[0.3735, 0.9619]` (`0.5884`, GPT-4) | 51.2x | 342 / 362 / 574 / 714 | 0.0001 / 0.0000 / 0.0000 / 0.0% |
| **Winogrande** | 1,267 | 0.000150 / 0.000148 / 0.000173 / 0.000182 | 0.000530 / 0.000590 | `[0.3844, 0.8193]` (`0.4349`, GPT-4) | 52.7x | 198 / 201 / 234 / 251 | 0.0000 / 0.0000 / 0.0000 / 0.0% |
| **Enterprise-NLP** | 925 | 0.001228 / 0.001139 / 0.002001 / 0.002341 | 0.005200 / 0.008853 | `[0.5449, 0.6443]` (`0.0995`, Claude-v2) | 81.5x | 1,172 / 1,166 / 1,517 / 1,749 | 0.0007 / 0.0000 / 0.0033 / 0.0% |
| **Chinese-Eval** | 782 | 0.000603 / 0.000332 / 0.001998 / 0.003055 | 0.001980 / 0.008359 | `[0.0070, 0.4808]` (`0.4738`, GPT-4) | 91.3x | 519 / 319 / 524 / 529 | **0.3484 / 0.0000 / 0.8956 / 40.4%** |
| **MBPP** | 425 | **0.001936** / 0.001853 / 0.002972 / 0.003655 | 0.008696 / 0.014111 | `[0.3294, 0.6871]` (`0.3576`, GPT-4) | **193.4x** | **87 / 97 / 172 / 232** | 0.0001 / 0.0000 / 0.0000 / 0.0% |
| **MT-Bench** | 80 | 0.004519 / 0.004737 / 0.007552 / 0.008188 | 0.021759 / 0.038317 | `[0.5237, 0.8063]` (`0.2825`, GPT-4) | **226.1x** | 290 / 414 / 1,209 / 1,696 | 0.0007 / 0.0000 / 0.0000 / 0.0% |
| `test` (residual) | 3 | 0.000079 / 0.000072 / 0.000096 / 0.000098 | 0.000242 / 0.000379 | `[0.0000, 0.6667]` (`0.6667`, Claude-v1) | 70.5x | 77 / 74 / 80 / 80 | 0.0000 / 0.0000 / 0.0000 / 0.0% |

#### Critical Mechanistic Insights for Heterogeneous Cost Shift `[OBSERVED]`
- **MBPP (Extreme Short-Prompt / Long-Output Cost Inversion):** `MBPP` has the **shortest prompts** of any benchmark domain (`median 87 chars`, `mean 96.8 chars`, `8.4x` shorter than the corpus median `727 chars`), yet generates long Python implementations, driving a query-mean cost of `0.001936` USD (`4.76x` higher than `MMLU` despite `5.2x` shorter prompts!) and a **`193.4x`** max-to-min model cost ratio (`3.22x` cross-model OOD/ID cost-shift dispersion: `0.91x` on `code-llama-34b` vs `2.92x` on `gpt-4-1106-preview`). Any ex-ante cost model extrapolating from prompt length severely underpredicts `MBPP` cost on frontier models.
- **Chinese-Eval (Bimodal Non-ASCII / Tokenizer Inflation):** `Chinese-Eval` (`782` dedup prompts across `16` sub-tasks) is sharply **bimodal**:
  - `408` prompts (`52.2%`) are 100% pure-ASCII English prompts (`chinese_zodiac`: `394`, `chinese-remainder-theorem`: `14`, both `non_ascii_ratio = 0.0000`);
  - `58` prompts (`7.4%`) are mixed English+CJK (`chinese_hard_translations`: `21`, mean `0.0452`; `chinese_tang_poetries`: `37`, mean `0.0746`);
  - `316` prompts (`40.4%`) are native-CJK sub-tasks (`12` sub-domains: `chinese_ancient_poetry` mean `0.9147`, `chinese_modern_poem_identification` `0.8901`, `Chinese_character_riddles` `0.8701`, `chinese-lantern-riddles` `0.8686`, `chinese_homonym` `0.8640`, `chinese_shi_jing` `0.8612`, `chinese_poem` `0.8596`, `chinese_song_ci` `0.8583`, `chinese_famous_novel` `0.8318`, `chinese_chu_ci` `0.7942`, `chinese_ancient_masterpieces_dynasty` `0.7788`, `chinese_idioms` `0.6244`).
  - This directly explains why BiCaR's per-model compact feature `pm_cols = (3,)` (`non_ascii_ratio`) isolates model-specific CJK UTF-8 byte-fallback tokenizer inflation without polluting English prompts `[INFERRED]`.

---

## 4. Exact RouterBench `0-shot -> 5-shot` Alignment Audit `[OBSERVED]`

Aligning `routerbench_0shot_compact.parquet` and `routerbench_5shot_compact.parquet` on `sample_id` confirms **exact task-level shift structure**:

1. **Only 4 of 28 Raw Domains Shifted:** Exactly `ARC-Challenge` (`1,470` raw-common / `1,456` NaN-clean), `HellaSwag` (`10,042`), `MMLU` (`14,042` raw-common / `14,037` dedup), and `Winogrande` (`1,267`) changed prompts (`frac_prompt_changed = 1.0000`, `cost_identical_frac = 0.0000`). Total shifted queries: **`26,821` raw-common**, **`26,807` NaN-clean**, **`26,802` clean deduplicated pairs** (`Suite 4A`).
2. **24 of 28 Domains Are 100.0% Identical:** All `9,676` remaining aligned queries (`grade-school-math`/GSM8K `7,450`, `MBPP` `427`, `MT-Bench` `80`, all `16` `chinese*` sub-tasks, all `4` Enterprise-NLP sub-tasks, and `test` `3`) have **`frac_prompt_changed = 0.0000`, `cost_identical_frac = 1.0000`, and `score_identical_frac = 1.0000`**.
3. **Exact Observed Per-Model `5-shot / 0-shot` Cost Ratios Across the 4 Shifted Tasks (`26,807` NaN-Clean Aligned Queries):**

| Model (11 LLMs) | 4-Task Mean Cost 0-shot (USD) | 4-Task Mean Cost 5-shot (USD) | **Ratio of Means (`mean5/mean0`)** | Suite 4A `te_p` Ratio (`5,361` rows) | Geom Mean `exp(mean log r)` | Median `med(c5/c0)` | All-36k Ratio of Means | 4-Task Score Delta (`5s - 0s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpt-4-1106-preview` | 0.001634 | 0.007963 | **4.8726x** | 4.9005x | 5.2031x | 5.7203x | 2.4118x | +0.0319 |
| `claude-instant-v1` | 0.000130 | 0.000638 | **4.8954x** | 4.9232x | 5.2411x | 5.7711x | 2.5997x | -0.0114 |
| `claude-v1` | 0.001300 | 0.006370 | **4.9017x** | 4.9292x | 5.2430x | 5.7603x | 2.7367x | +0.0243 |
| `gpt-3.5-turbo-1106` | 0.000162 | 0.000795 | **4.9044x** | 4.9319x | 5.2499x | 5.7863x | 2.9118x | +0.0918 |
| `claude-v2` | 0.001300 | 0.006382 | **4.9096x** | 4.9368x | 5.2526x | 5.7769x | 2.5436x | **-0.1690** |
| `mistralai/mistral-7b-chat` | 0.000032 | 0.000159 | **4.9256x** | 4.9532x | 5.2784x | 5.8000x | 3.0363x | +0.2637 |
| `WizardLM/WizardLM-13B-V1.2` | 0.000048 | 0.000238 | **4.9257x** | 4.9532x | 5.2781x | 5.8045x | 2.9143x | +0.1469 |
| `meta/code-llama-instruct-34b-chat` | 0.000125 | 0.000617 | **4.9263x** | 4.9538x | 5.2795x | 5.8000x | 3.1001x | **+0.4109** |
| `mistralai/mixtral-8x7b-chat` | 0.000097 | 0.000477 | **4.9266x** | 4.9542x | 5.2796x | 5.8000x | 3.0759x | +0.1406 |
| `meta/llama-2-70b-chat` | 0.000145 | 0.000716 | **4.9336x** | 4.9609x | 5.2871x | 5.8172x | 3.0685x | +0.3773 |
| `zero-one-ai/Yi-34B-Chat` | 0.000129 | 0.000635 | **4.9423x** | 4.9700x | 5.3013x | 5.8276x | 3.0069x | +0.0922 |

**Per-Task Shifted Cost Ratios (Across All 11 Models) `[OBSERVED]`:**
- `HellaSwag` (`n=10,042`): ratio of means `[3.590x .. 3.636x]` (geometric mean `[3.833x .. 3.889x]`).
- `ARC-Challenge` (`n=1,456`): ratio of means `[5.471x .. 5.638x]` (geometric mean `[5.630x .. 5.814x]`).
- `MMLU` (`n=14,042`): ratio of means `[6.155x .. 6.237x]` (geometric mean `[6.286x .. 6.392x]`).
- `Winogrande` (`n=1,267`): ratio of means `[6.564x .. 6.961x]` (geometric mean `[6.584x .. 6.981x]`).
- Shifted 4-task mean prompt length jumps from `687.2` chars (0-shot) to `3,352.1` chars (5-shot), a **`4.878x`** ratio matching the cost ratio almost identically.

> **Absolute-Truth Reconciliation Note `[OBSERVED]`:** Earlier planning notes in `state/experimental_protocol.json:58` and `run_main_experiments.py:424` informally described the RouterBench 0-shot -> 5-shot shift as `"~3.85x"`. Direct measurement on the actual Parquet files proves the exact 4-task per-model ratio of means is **`[4.8726x .. 4.9423x]`** (or **`[4.9005x .. 4.9700x]`** on Suite 4A's 20% `te_p` test split, and **`[4.903x .. 4.973x]`** for `C5_te / Ch_0` under wrapper-hidden prediction; `~3.85x` only approximates HellaSwag's geometric mean `[3.833x .. 3.889x]` or the all-36k ratio-of-medians upper end `[3.42x .. 3.82x]`). Crucially, the **cross-model uniformity** required by Theorem 1A holds with extraordinary tightness: across all 11 models, the 4-task shift multiplier varies by only **`1.43%`** (`4.9423 / 4.8726 = 1.0143`), in stark contrast to the `1.43x–9.09x` cross-model dispersion observed in LODO domain shifts.

---

## 5. AutoBench-2026-10 Deep EDA (`252` Prompts × `20` Oct-2026 Frontier LLMs) `[OBSERVED]`

### 5.1 Upstream Release Disclosure
- **No Raw Prompt Text:** Upstream `AutoBench/router-benchmark-2026-10` intentionally omits prompt strings from both `answers.parquet` and `decisions.parquet`.
- **Two Distinct Structural Partitionings:**
  - `answers.parquet` embeds 6 sub-corpus buckets inside `prompt_id`: `q-corpus-1/q100_1` (`30` prompts), `q100_6` (`100`), `q20_2` (`20`), `q50_3` (`2`), `q50_4` (`50`), `q50_5` (`50`).
  - `decisions.parquet` (`7,046` rows, `28` evaluation passes) logs routing decisions of **`7` evaluated router systems** (in the `subject` column) grouped into `3` waves (`wave1_reference`, `wave2_headline`, `wave2_secondary`). Thus, `decisions.parquet["subject"]` identifies **router benchmarks/systems**, not prompt topics.

### 5.2 Complete 20-Model Cost & Quality Profile (`answers.parquet`, `5,040` Rows) `[OBSERVED]`

Scores follow a `[1, 5]` multi-judge rubric (`n_judges = 10` on `4,425 / 5,040` rows, `9` on `423` rows, `0` on `107` unscored rows). Max-to-min model mean cost spans **`352.5x`** (`Gpt-oss-120b` at `0.000220` USD vs `Gpt-5.6-sol` at `0.077406` USD, p99 `0.673850` USD, max `0.792489` USD).

| Model (20 Oct-2026 LLMs) | Valid `Q` / `252` | Missing `Q` | `Cost == 0` | Mean Score (`[1,5]`) | Score SD | Mean Cost (USD) | Median Cost (USD) | P95 Cost (USD) | P99 Cost (USD) | Max Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Gpt-oss-120b` | 252 | 0 | 0 | 4.1232 | 0.9172 | **0.000220** | 0.000169 | 0.000604 | 0.000827 | 0.000866 |
| `Gemma-4-31b-it` | 252 | 0 | 1 | 4.3455 | 0.7291 | 0.000230 | 0.000178 | 0.000640 | 0.001168 | 0.001465 |
| `Deepseek-v4-flash-0731` | 245 | 7 | 7 | 4.5873 | 0.5020 | 0.000503 | 0.000192 | 0.002260 | 0.003387 | 0.003671 |
| `Qwen3.5-9b` | 223 | 29 | 27 | 4.1545 | 0.8386 | 0.000909 | 0.000801 | 0.002149 | 0.003584 | 0.004664 |
| `Hy3` | 252 | 0 | 0 | 4.6088 | 0.4654 | 0.000943 | 0.000638 | 0.002620 | 0.004533 | 0.005192 |
| `Muse-glimmer-30b` | 252 | 0 | 0 | 4.3530 | 0.7184 | 0.001093 | 0.000832 | 0.002756 | 0.004764 | 0.005608 |
| `Nemotron-3.5-lightning` | 252 | 0 | 0 | 4.3583 | 0.6857 | 0.001498 | 0.000585 | 0.007128 | 0.010009 | 0.012791 |
| `Minimax-m3` | 244 | 8 | 8 | 4.6518 | 0.4245 | 0.004236 | 0.002250 | 0.010538 | 0.041377 | 0.070638 |
| `Gpt-5.6-luna` | 251 | 1 | 0 | 4.7386 | 0.3254 | 0.004317 | 0.001562 | 0.016002 | 0.021723 | 0.024137 |
| `GLM-5.2` | 247 | 5 | 5 | 4.6739 | 0.3352 | 0.005010 | 0.001788 | 0.022806 | 0.043626 | 0.070568 |
| `Grok-4.3` | 252 | 0 | 0 | 4.4433 | 0.6382 | 0.005037 | 0.003374 | 0.012194 | 0.036982 | 0.049107 |
| `GLM-5.3` | 243 | 9 | 10 | 4.6506 | 0.3990 | 0.005499 | 0.002969 | 0.015696 | 0.045002 | 0.100461 |
| `Nemotron-3-ultra-550b-a55b` | 244 | 8 | 7 | 4.4943 | 0.5909 | 0.006655 | 0.002399 | 0.027896 | 0.066889 | 0.086904 |
| `Gemini-3.7-flash` | 251 | 1 | 1 | 4.6754 | 0.3721 | 0.010661 | 0.005469 | 0.036880 | 0.090305 | 0.123760 |
| `Muse-spark-1.2` | 251 | 1 | 1 | 4.5603 | 0.5699 | 0.011451 | 0.008238 | 0.026312 | 0.067161 | 0.226947 |
| `Kimi-k2.6` | 238 | 14 | 13 | 4.6908 | 0.3521 | 0.013745 | 0.007288 | 0.046934 | 0.086067 | 0.093617 |
| `Qwen3.8-max` | 246 | 6 | 6 | 4.7388 | 0.3157 | 0.015874 | 0.008009 | 0.045156 | 0.129730 | 0.143198 |
| `Grok-4.6` | 247 | 5 | 5 | 4.5950 | 0.4906 | 0.016071 | 0.009192 | 0.044353 | 0.088212 | 0.181614 |
| `Claude-sonnet-5` | 243 | 9 | 7 | 4.7329 | 0.3642 | 0.039059 | 0.014233 | 0.151151 | 0.378603 | 0.478884 |
| **`Gpt-5.6-sol`** | 248 | 4 | 4 | **4.7832** | 0.2636 | **0.077406** | 0.023935 | 0.375438 | **0.673850** | **0.792489** |

### 5.3 AutoBench-2026-10 `decisions.parquet` Subject Breakdown & Sub-Corpus Summary `[OBSERVED]`

**Router Subjects in `decisions.parquet` (`7,046` Rows, `28` Passes):**

| Group | Subject (Evaluated Router) | Passes | Total Rows | Scored Rows | Lookup Holes (`%`) | Mean Score (`[1,5]`) | Mean Cost (USD) |
|---|---|---:|---:|---:|---:|---:|---:|
| `wave1_reference` | `Not Diamond` | 12 | 3,024 | 2,910 | 114 (3.8%) | 4.5615 | 0.035394 |
| `wave1_reference` | `OpenRouter Auto` | 4 | 1,008 | 975 | 33 (3.3%) | 4.6738 | 0.016326 |
| `wave2_headline` | `Azure Model Router` | 3 | 756 | 256 | **500 (66.1%)** | 4.5859 | 0.033474 |
| `wave2_headline` | `Brick` | 1 | 252 | 241 | 11 (4.4%) | 4.5764 | 0.003109 |
| `wave2_headline` | `In-house FrugalGPT cascade` | 1 | 242 | 235 | 7 (2.9%) | 4.5691 | 0.010353 |
| `wave2_headline` | `NadirClaw` | 1 | 252 | 249 | 3 (1.2%) | 4.5529 | 0.051360 |
| `wave2_headline` | `OrcaRouter` (constrained) | 3 | 756 | 749 | 7 (0.9%) | 4.2764 | 0.000317 |
| `wave2_secondary` | `OrcaRouter` (native) | 3 | 756 | 676 | 80 (10.6%) | 4.2346 | 0.000290 |

**Prompt Sub-Corpora in `answers.parquet` (from `prompt_id` prefix):**

| Sub-Corpus | Unique Prompts | Pool Mean Score | Model Score Span `[Min, Max]` | Pool Cost: Mean / Med / P95 / P99 (USD) | Max/Min Model Cost Ratio |
|---|---:|---:|---|---|---:|
| `q-corpus-1/q100_1` | 30 | 4.5864 | `[4.1698, 4.8058]` | 0.015911 / 0.002559 / 0.060120 / 0.368520 | 648.1x |
| `q-corpus-1/q100_6` | 100 | 4.5317 | `[4.0551, 4.7831]` | 0.009470 / 0.001989 / 0.040051 / 0.129281 | 214.5x |
| `q-corpus-1/q20_2` | 20 | 4.5405 | `[3.8719, 4.7809]` | 0.009641 / 0.002141 / 0.032493 / 0.120526 | 384.8x |
| `q-corpus-1/q50_3` | 2 | 4.4167 | `[3.5679, 4.8314]` | 0.009687 / 0.002727 / 0.029290 / 0.079541 | 260.3x |
| `q-corpus-1/q50_4` | 50 | 4.5791 | `[4.1575, 4.8230]` | 0.010345 / 0.002118 / 0.040134 / 0.155125 | 358.4x |
| `q-corpus-1/q50_5` | 50 | 4.5369 | `[4.1298, 4.7905]` | 0.012469 / 0.002615 / 0.042146 / 0.175505 | 481.1x |

---

## 6. Cross-Domain Cost-Shift Heterogeneity Synthesis (`seed=42` LODO Audit) `[OBSERVED]`

Across all 10 confirmatory LODO folds, raw OOD-vs-ID mean cost shifts are strongly **heterogeneous across models**, directly motivating BiCaR's hierarchical (shared + per-model) online billing calibration (`Theorem 1B`) in contrast to RouterBench 0-shot -> 5-shot's `1.014x` uniform shift (`Theorem 1A`):

| Benchmark | Held-Out OOD Domain | LODO Split Counts (`id_tr / id_val / id_te / ood_te`) | Min Model OOD/ID Cost Ratio | Max Model OOD/ID Cost Ratio | Cross-Model Shift Dispersion |
|---|---|---|---:|---:|---:|
| SPROUT-o3mini | `MMLU-Pro` | 18,760 / 6,253 / 6,254 / 11,745 | 0.18x (`titan-premier`) | 1.62x (`llama-3.2-3b`) | **9.09x** |
| SPROUT-o3mini | `RAGBench` | 24,810 / 8,270 / 8,270 / 1,662 | 0.83x (`o3-mini`) | 3.89x (`mixtral-8x7b`) | **4.69x** |
| SPROUT-o3mini | `MuSR` | 25,369 / 8,456 / 8,457 / 730 | 0.76x (`gpt-4o-mini`) | 2.18x (`llama-3-405b`) | **2.87x** |
| SPROUT-o3mini | `GPQA` | 25,522 / 8,507 / 8,507 / 476 | 1.02x (`claude-3.5-sonnet`) | 2.13x (`o3-mini`) | **2.09x** |
| SPROUT-o3mini | `MATH` | 20,017 / 6,672 / 6,672 / 9,651 | 0.72x (`claude-3.5-sonnet`) | 1.48x (`llama-3.2-1b`) | **2.06x** |
| RouterBench-0shot | `MBPP` | 21,634 / 7,211 / 7,211 / 425 | 0.91x (`code-llama-34b`) | 2.92x (`gpt-4-1106`) | **3.22x** |
| RouterBench-0shot | `Chinese-Eval` | 21,419 / 7,140 / 7,140 / 782 | 0.47x (`claude-instant`) | 0.87x (`gpt-4-1106`) | **1.86x** |
| RouterBench-0shot | `GSM8K` | 17,419 / 5,806 / 5,806 / 7,450 | 2.52x (`llama-2-70b`) | 4.38x (`gpt-4-1106`) | **1.74x** |
| RouterBench-0shot | `MMLU` | 13,466 / 4,489 / 4,489 / 14,037 | 0.32x (`gpt-4-1106`) | 0.52x (`code-llama-34b`) | **1.62x** |
| RouterBench-0shot | `Enterprise-NLP` | 21,334 / 7,111 / 7,111 / 925 | 1.21x (`Yi-34B-Chat`) | 1.73x (`claude-v2`) | **1.43x** |
| *Control (Uniform)* | *RB 0-shot -> 5-shot (4 tasks)* | *26,807 clean aligned queries* | *4.87x (`gpt-4-1106`)* | *4.94x (`Yi-34B-Chat`)* | ***1.014x*** |
