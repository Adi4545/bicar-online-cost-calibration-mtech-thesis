# Fresh External Benchmark Discovery & Contamination Audit Report

**Division E — Agents 34 & 40**  
**Date:** 2026-11-26  
**Strict Contamination Rule Compliance:** Inspected ONLY upstream schema, license, row/model/domain counts, missingness, token/cost units, and exact `prompt_hash` / 200-char-prefix overlap against all existing datasets in `data/raw/`. Zero routing methods were executed and zero quality/cost trade-offs were inspected. All temporary download files were deleted immediately after projection.

---

## 1. Executive Summary & Accepted Compact Benchmarks

Three clean, complete, zero-overlap wide Parquet datasets totaling **1.246 MB** (`1,246,415` bytes, well under the 200 MB limit) were built under `path_b/data/`:

| Local Artifact (`path_b/data/`) | Epistemic Classification | Upstream Repo & Commit SHA | Rows × Models | Domains | Cost Unit | Max Overlap vs `data/raw/` (Hash / 200-char) | SHA-256 |
|---|---|---|---:|---:|---|---|---|
| [fusionbench_partial_test_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/data/fusionbench_partial_test_compact.parquet) | `UNTOUCHED_OFFICIAL_TEST_SPLIT` | `ulab-ai/FusionBench` (`partial_test`, `3ccab482...`) | 661 × 20 | 14 | micro-USD (loader converts to USD) | 0 / 0 | `1571eb595d975a24df1371391b31d7058f7be1f280f0e35847d51e7b180e2371` |
| [llmrouter_qa_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/data/llmrouter_qa_compact.parquet) | `FRESH_EXTERNAL_BENCHMARK` | `luisrui/LLMRouter-QA-Bench` (`nq_1500x6` + `popqa_1500x6`, `5c2f6ad3...`) | 6,313 × 5 | 3 (`popqa`, `nq`, `hotpotqa`) | USD | 0 / 0 | `208fb64ac05070bd411ce481719ba932a6a177ff3faf606f03e1f11048482f0d` |
| [llmrouter_qa_multihop_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/data/llmrouter_qa_multihop_compact.parquet) | `FRESH_EXTERNAL_BENCHMARK` | `luisrui/LLMRouter-QA-Bench` (`bamboogle_1500x6` + `musique_1500x6`, `5c2f6ad3...`) | 4,036 × 5 | 2 (`musique`, `bamboogle`) | USD | 0 / 0 | `2912df1ab24ab865bb7d95508780d356d86e8fe6038b2af4af37071bd5b80808` |

---

## 2. Candidate-by-Candidate Audit

### Candidate 1: `ulab-ai/FusionBench` (`3ccab4823df6c633891fec42aad74e75495f2f8b`)
- **`full_test/data-00000-of-00001.parquet` (16.25 MB, 69,278 rows, 61,161 unique queries) — `EXCLUDED`:**
  - Contains only 7 prompt/ground-truth columns (`query`, `task_description`, `task_name`, `task_id`, `ground_truth`, `metric`, `task_category`).
  - Contains **zero** LLM evaluation columns (`llm`, `performance`, `cost`, `input_tokens_num`, `output_tokens_num`, `input_price`, `output_price` are absent). Therefore it cannot be pivoted into a wide multi-LLM routing table. (Also shares 96 `prompt_hash` and 103 200-char-prefix entries with `data/raw/fusionbench_compact.parquet`.)
- **`partial_test/data-00000-of-00001.parquet` (6.88 MB, 27,760 rows, 1,388 unique queries) — `UNTOUCHED_OFFICIAL_TEST_SPLIT`:**
  - Contains all 16 schema columns matching `train`, split cleanly into two disjoint 694-query sets: 694 prompts evaluated on the exact 20 base LLMs from `fusionbench_compact.parquet` (`13,880` rows, 0 nulls) and 694 separate prompts evaluated on 20 `*_think` variants (`13,880` rows).
  - For the 694 base-LLM prompts, `13` matched `data/raw/fusionbench_compact.parquet` by exact `prompt_hash` and `20` additional SQuAD prompts shared a 200-char context prefix (`33` total prefix-200 overlaps). Dropping all `33` leaves **661 complete rows × 20 LLMs** across all 14 domains (`math`: 56, `natural_qa`: 50, `trivia_qa`: 50, `gsm8k`: 50, `commonsense_qa`: 50, `hellaswag`: 50, `openbook_qa`: 49, `mmlu`: 48, `arc_challenge`: 48, `boolq`: 47, `human_eval`: 44, `gpqa`: 41, `mbpp`: 41, `squad`: 37), with **0 missing scores/costs** and **0 prompt-hash / 0 200-char-prefix overlap** against all `data/raw/` datasets.
  - Verified directly with `src/data/loaders.py:load_fusionbench(..., return_tokens=True)`. Cost is stored in micro-USD (consistent with `fusionbench_compact.parquet`, converted to USD by `load_fusionbench`).

### Candidate 2: `luisrui/LLMRouter-QA-Bench` (`5c2f6ad3cc73e96331ea53276336f83f3fa1ecaa`)
- **License & Provenance:** HuggingFace `cardData` is `None` (no SPDX license tag on repo). Each `*_1500x6` subset evaluates 6 LLMs with authentic `input_tokens`, `output_tokens`, binary exact/contains-EM `performance` (`0.0` or `1.0`), and TogetherAI API pricing in `*_pool_llm.json` (USD per 1M tokens, consistent across subsets for every shared model).
- **Excluded Subsets:**
  - `hotpotqa_1500x6` (`EXCLUDED`): `routing_data_test.csv` (`3,000` rows) has all `0.0` `performance`; `hotpot_pool_llm.json` assigns `$0.0/$0.0` pricing to 4 of 6 models; `train` mixes metrics (`em_mc`, `GSM8K`, `MATH`, `f1_score`) and overlaps `205` prompts with `fusionbench_compact.parquet` and `177` with `sprout_o3mini_compact.parquet`.
  - `nq/routing_data` (`EXCLUDED`): all `0.0` `performance` across all `420` train+test rows.
- **Accepted Fresh External Benchmarks (Zero Overlap Across All Datasets):**
  - Because the remaining four subsets use slightly different 6-model pools (sharing 5 models within pairs and 3 across all 4), they are packaged into two mutually disjoint 5-model compact Parquet matrices:
    1. `llmrouter_qa_compact.parquet` (`nq_1500x6` + `popqa_1500x6`): **6,313** unique complete prompts × **5** LLMs (`arcee-ai/trinity-mini-base`, `llama-3.3-70b-instruct`, `llama-4-maverick`, `mixtral-8x7b-instruct-v0.1`, `muranai/gemma-3n-e4b-it-gguf`), **3** domains (`popqa`: 4,212, `nq`: 1,244, `hotpotqa`: 857), `official_split` (`train`: 2,978, `test`: 3,335), **0** missing cells, authentic USD costs in `[8.0e-7, 5.15e-4]`.
    2. `llmrouter_qa_multihop_compact.parquet` (`bamboogle_1500x6` + `musique_1500x6`): **4,036** unique complete prompts × **5** LLMs (`arcee-ai/trinity-mini-base`, `kimi-k2`, `llama-3.3-70b-instruct`, `muranai/gemma-3n-e4b-it-gguf`, `qwen2.5-7b-instruct`), **2** domains (`musique`: 3,911, `bamboogle`: 125), `official_split` (`train`: 1,599, `test`: 2,437), **0** missing cells, authentic USD costs in `[1.0e-6, 1.47e-3]`.

### Candidate 3 & Other Compact HF Candidates
- **`AutoBench/AutoBench_Results_20_LLMs` (`14ffd7da...`, MIT, 13.28 MB) — `EXCLUDED`:** 3,400 rows (170 questions × 20 LLMs, 10 topics) with peer-judge ranks and latency (`answer_generation_duration`), but **zero** token counts, API prices, or monetary cost columns.
- **`FloTorch/llm_routing_dataset_with_pubmedqa` (`4ae32e29...`, 0.20 MB) — `EXCLUDED`:** 2,328 rows with only 2 columns (`query`, `ground_truth_llm` list string); lacks per-model quality scores, token counts, costs, and domains.
- **`Lurume/llm-routing-response-bank` (`547beb31...`, ODC-BY-4.0) — `EXCLUDED`:** Has 5 frontier models × 13,315 tasks with `official_usd` and token usage, but `tasks_eval.jsonl` (4,135.6 MB) and `responses_eval.jsonl` (942.1 MB) far exceed the `< 100 MB` compact limit and `gpqa_diamond` prompts are withheld/hash-only.
- **Other screened HF repos (`EXCLUDED`):** `NPULH/LLMRouterBench` (1,283.5 MB), `jaycentg/prompt-response-llmrouterbench` (5,523.6 MB), and `GeorgeZhang20/10k-LLM-Router-Training` (533.3 MB) exceed 100 MB; `rawhill/llm-router-arena-coding` (9.5 MB) is pairwise preference data without costs/tokens; `task-aware-llm-council/router_dataset*` and `sabman/llmrouter` lack multi-LLM scores and costs.

---

## 3. Full Cross-Dataset Leakage Check Summary

Every saved file under `path_b/data/` has **0** `prompt_hash` overlaps and **0** 200-char-prefix overlaps against:
- `data/raw/sprout_o3mini_compact.parquet`
- `data/raw/routerbench_0shot_compact.parquet`
- `data/raw/fusionbench_compact.parquet`
- `data/raw/autobench_2026_questions.csv`
- Each other (`fusionbench_partial_test_compact.parquet`, `llmrouter_qa_compact.parquet`, `llmrouter_qa_multihop_compact.parquet`).

Full machine-readable metadata, SHA-256 digests, and overlap matrices are recorded in [fresh_benchmark_provenance.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/data/fresh_benchmark_provenance.json).
