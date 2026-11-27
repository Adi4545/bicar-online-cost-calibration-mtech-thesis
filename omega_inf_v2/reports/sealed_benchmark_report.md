# Sealed Fresh Benchmark Discovery & Contamination Audit Report

**Divisions G+H — Roles 51 & 55 (Sealed Fresh Benchmark Discovery Scientist)**  
**Date:** 2026-11-26  
**Strict Contamination Firewall Compliance:** Inspected **ONLY** upstream schema, license, repo/commit provenance, row/model/domain counts, missingness, cost/token units, and exact `prompt_hash` / normalized 200-character-prefix overlap against all existing datasets (`data/raw/*`, `path_b/data/*`) and each other. Zero routing policies, offline predictors, accuracy benchmarks, or cost-quality correlations were executed. All temporary HuggingFace downloads and hub cache folders created during this audit were deleted immediately after projection.

---

## 1. Executive Summary & Sealed Compact Benchmarks

Three clean, complete, zero-overlap wide Parquet datasets totaling **3.007 MB** (`3,007,104` bytes, well under the `< 25 MB` target and `< 80 MB` cap) were curated and sealed under `omega_inf_v2/data/`:

| Local Artifact (`omega_inf_v2/data/`) | Epistemic Classification | Upstream Repo & Commit SHA | Rows × Models | Domains | Cost Unit | Overlap vs `data/raw/*` & `path_b/data/*` (Hash / 200-char) | SHA-256 |
|---|---|---|---:|---:|---|---|---|
| [fusionbench_think_test_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/data/fusionbench_think_test_compact.parquet) | `SEALED_OFFICIAL_TEST_REASONING_SPLIT` | `ulab-ai/FusionBench` (`partial_test`, `3ccab482...`) | 126 × 20 | 6 | micro-USD (`load_fusionbench` converts to USD) | **0 / 0** | `39724718091ec107090dcc6ddc29c9b6bad7e367a45105eb1f24142be122c595` |
| [llmrouterbench_frontier_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/data/llmrouterbench_frontier_compact.parquet) | `SEALED_FRESH_EXTERNAL_BENCHMARK` | `GL3MON/llmrouterbench-modernbert-embeddings` (`634ce792...`) / `NPULH/LLMRouterBench` (`b95870f9...`, MIT) | 4,303 × 10 | 5 | USD | **0 / 0** | `7ddbdd0b3801121994a35139f4e28a25b1c4578088b9f49ef8759082d370892c` |
| [llmrouterbench_winogrande_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/data/llmrouterbench_winogrande_compact.parquet) | `SEALED_FRESH_EXTERNAL_BENCHMARK` | `GL3MON/llmrouterbench-modernbert-embeddings` (`634ce792...`) / `NPULH/LLMRouterBench` (`b95870f9...`, MIT) | 1,267 × 11 | 1 (`winogrande`) | USD | **0 / 0** | `8f25af2fc97cd9aec468e41098ca4e0a4e4b64c34a2bb9dba7ff8cdedaab2d53` |

---

## 2. Dataset Details & Integrity Audits

### 2.1 `fusionbench_think_test_compact.parquet` (`ulab-ai/FusionBench`, `partial_test`, commit `3ccab4823df6c633891fec42aad74e75495f2f8b`)
- **Schema & Units:** Wide schema (`126 × 123`) matching [fusionbench_partial_test_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/data/fusionbench_partial_test_compact.parquet): `prompt_hash`, `prompt`, `domain`, and per-model `score__*`, `cost__*`, `in_tok__*`, `out_tok__*`, `p_in__*`, `p_out__*` across **20 `*_think` LLMs** (`codegemma-7b_think` through `qwen2.5-7b-instruct_think`). Verified directly with `src/data/loaders.py:load_fusionbench(..., return_tokens=True)`.
- **Completeness & Ranges:** `0` missing score/cost/token cells; `score` in `[0.0, 1.0]`; `cost` preserved in micro-USD `[2.9, 2441.36]` (`[2.9e-6, 0.00244136]` USD); `in_tok` in `[16.0, 126.0]`; `out_tok` in `[1.0, 1551.0]`.
- **Domain Counts (6 domains):** `trivia_qa`: 50, `natural_qa`: 50, `gsm8k`: 13, `math`: 10, `arc_challenge`: 2, `openbook_qa`: 1.
- **Important Structural Contamination Finding:** All 694 `*_think` queries in upstream `partial_test` are CoT-suffixed (`"Let's think step by step"`) re-promptings of the exact same 694 underlying questions used in the non-think `partial_test` split ([fusionbench_partial_test_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/data/fusionbench_partial_test_compact.parquet)). Applying strict deduplication by `prompt_hash` (`0` hits) and normalized 200-character prefix (`30` hits vs `data/raw/fusionbench_compact.parquet` + `538` hits vs `path_b/data/fusionbench_partial_test_compact.parquet` = `568` dropped) leaves **126 rows** whose prompts are `< 200` characters (where `"Let's think step by step"` changed the 200-character prefix). These 126 rows pass `0 / 0` `prompt_hash` and `prefix200` overlap against all `data/raw/*` and `path_b/data/*` files, while downstream evaluators should note that their underlying short question stems correspond to the `<200`-char non-think prompts in `fusionbench_partial_test_compact.parquet`.

### 2.2 `llmrouterbench_frontier_compact.parquet` (`GL3MON/llmrouterbench-modernbert-embeddings` / `NPULH/LLMRouterBench`, MIT)
- **Source Splits Combined:** `hybrid` (`aime`), `v1` (`arc-agi`), `subset_500` (`hle` + `simpleqa`), and `test_3000` (`mmlupro`), projected without the 768-dim embedding/raw-output columns.
- **Schema & Models (`4,303 × 45`):** `prompt_hash`, `prompt`, `domain`, `subdataset`, `official_split` (`test`: 4,303), plus `score__*`, `cost__*`, `in_tok__*`, `out_tok__*` for **10 frontier/reasoning LLMs**:
  `claude-sonnet-4`, `deepseek-r1-0528`, `deepseek-v3-0324`, `gemini-2.5-flash`, `gemini-2.5-pro`, `glm-4.6`, `gpt-5`, `intern-s1`, `kimi-k2-0905`, `qwen3-235b-a22b-2507`.
- **Domain Counts (5 domains):** `mmlupro`: 2,911, `simpleqa`: 500, `hle`: 488, `arc-agi`: 349, `aime`: 55.
- **Completeness & Ranges:** `0` missing score/cost/token cells; `score` in `[0.0, 1.0]`; `cost` in USD `[1.376e-05, 0.49755875]`; `in_tok` in `[10.0, 16563.0]`; `out_tok` in `[1.0, 66189.0]`.
- **Deduplication Audit:** Excluded meta-router `openrouter`, partial/high-failure models, and zero-cost local models; filtered `129` queries with failed/zero-cost API cells and `28` queries overlapping existing datasets on `origin_query` (even though templated `prompt` overlap was `0`), yielding **4,303** complete rows with **0 / 0** overlap across all datasets.

### 2.3 `llmrouterbench_winogrande_compact.parquet` (`GL3MON/llmrouterbench-modernbert-embeddings` / `NPULH/LLMRouterBench`, MIT)
- **Source Split:** `valid` (`winogrande`).
- **Schema & Models (`1,267 × 49`):** `prompt_hash`, `prompt`, `domain` (`winogrande`: 1,267), `subdataset` (`valid`), `official_split` (`validation`: 1,267), plus `score__*`, `cost__*`, `in_tok__*`, `out_tok__*` for **11 open-weight 7B–9B LLMs** with strictly positive authentic USD costs:
  `DeepHermes-3-Llama-3-8B-Preview`, `DeepSeek-R1-0528-Qwen3-8B`, `DeepSeek-R1-Distill-Qwen-7B`, `Fin-R1`, `Intern-S1-mini`, `Llama-3.1-8B-Instruct`, `Llama-3.1-8B-UltraMedical`, `Llama-3.1-Nemotron-Nano-8B-v1`, `NVIDIA-Nemotron-Nano-9B-v2`, `Qwen3-8B`, `gemma-2-9b-it`. (Excluded 9 models whose upstream `cost` column was `0.0` across all 1,267 rows.)
- **Completeness & Ranges:** `0` missing score/cost/token cells; `score` in `[0.0, 1.0]`; `cost` in USD `[2.745e-06, 0.00522776]`; `in_tok` in `[113.0, 202.0]`; `out_tok` in `[35.0, 32648.0]`.

---

## 3. Cross-Dataset Contamination Check Summary

All 3 sealed files under `omega_inf_v2/data/` were verified to have **0** `prompt_hash` overlaps and **0** normalized 200-char-prefix overlaps against:
- `data/raw/sprout_o3mini_compact.parquet`
- `data/raw/routerbench_0shot_compact.parquet`
- `data/raw/routerbench_5shot_compact.parquet`
- `data/raw/fusionbench_compact.parquet`
- `data/raw/autobench_2026_questions.csv`
- `path_b/data/fusionbench_partial_test_compact.parquet`
- `path_b/data/llmrouter_qa_compact.parquet`
- `path_b/data/llmrouter_qa_multihop_compact.parquet`
- Each other (`fusionbench_think_test_compact.parquet`, `llmrouterbench_frontier_compact.parquet`, `llmrouterbench_winogrande_compact.parquet`).

Full machine-readable metadata, SHA-256 digests, excluded candidate audit (`AutoBench/router-benchmark-2026-10` `wave3`, `AgentsSci/EMNLP_Cost-Aware-Protocol-Routing`, `Newbeing/PACE-LLMRouterBench`, `amilmshaji/multillm-route-instruct*`, `luisrui/LLMRouter-QA-Bench` degenerate subsets, etc.), and overlap matrices are stored in [sealed_benchmark_provenance.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/data/sealed_benchmark_provenance.json).
