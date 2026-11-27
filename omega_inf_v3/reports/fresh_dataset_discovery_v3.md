# Fresh Untouched Dataset Discovery & Sealing Audit (`omega_inf_v3`)

**Date (UTC):** `2026-11-26T21:33:00Z`  
**Role:** Subagent W1-6 — Fresh Untouched Dataset Discovery Scientist (Division F Roles 29, 30)  
**Sealing Policy:** Strict zero-evaluation sealing enforced. Inspected ONLY upstream schemas, licenses, HF commit SHAs, row/model/domain counts, missingness, cost/token ranges, OLS tariff consistency, and exact `prompt_hash` / normalized `prefix200` overlap against all 14 existing data files (`data/raw/*`, `path_b/data/*`, `omega_inf_v2/data/*`) and each other. **Zero routing evaluations, zero predictor fits, and zero hyperparameter tuning were performed.**

---

## 1. Newly Acquired & Sealed Benchmarks (`4.902 MB` Total `<= 5.0 MB` Budget)

| Artifact | Source Repo & Commit SHA | License | Rows × Models | Domains / Subdatasets | Size (Bytes / MB) | `in_tok` / `out_tok` | Overlap vs All 14 Existing + Each Other |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| [r2bench_routerarena_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/data/r2bench_routerarena_compact.parquet) | `JiaqiXue/R2-Bench-RouterArena` (`3c3e133d6061bb391a8a8086c3d780bd22929fb6`) | Academic / Research (`LICENSE_NOTE.md`) | `8,392 × 12` | `18` coarse / `36` fine | `2,529,617` (`2.530 MB`) | Exact (`[43, 3334]` / `[0, 2048]`) | **`0 / 0`** (`prompt_hash` / `prefix200`) |
| [xroutebench_memory_ts_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/data/xroutebench_memory_ts_compact.parquet) | `ulab-ai/xRouteBench` (`ea4b6e1b29d9a734f55f0a637baf326bad6aa681`) | `MIT` | `2,680 × 18` | `3` coarse / `9` fine (`locomo`, `longmemeval`, `timeseries`) | `2,372,634` (`2.373 MB`) | Exact (`[229, 4690]` / `[0, 1112]`) | **`0 / 0`** (`prompt_hash` / `prefix200`) |
| **Total `omega_inf_v3/data/`** | — | — | `11,072` queries | `21` domains / `45` subdatasets | **`4,902,251` (`4.902 MB` / `4.675 MiB`)** | **100% populated, 0 missing cells** | **`0 / 0` everywhere** |

---

## 2. Dataset Details & Suitability Assessment

### 2.1 `r2bench_routerarena_compact.parquet` (`JiaqiXue/R2-Bench-RouterArena`)
- **Models (12 identifiable real LLMs):** `Qwen3-Coder-Next`, `claude-3-haiku-20240307`, `gemini-flash`, `gpt-4o`, `gpt-5.2`, `ministral-3-14b-2512`, `ministral-3-3b-2512`, `ministral-3-8b-2512`, `qwen3-235b-a22b-2507`, `qwen3-30b-a3b-instruct-2507`, `qwen3-coder-30b-a3b-instruct`, `qwen3-next-80b-a3b-instruct`.
- **Filtering Audit:** From `10,018` raw entries per model in `budget_sweep/*/concise.json`, `8,400` queries had positive realized `cost > 0`, `accuracy`, and `token_usage` across all 12 models. Dropping `6` rows with negative BLEU/ROUGE scores (`NarrativeQA`, `WMT19-lt-en`) and `2` internal duplicate `prompt_hash` rows yields **`8,392` clean rows** with `0` missing cells, `score` in `[0.0, 1.0]`, and USD `cost` in `[7.18e-6, 0.03310475]`.
- **Historical Tariff Replay Verification:** OLS regression of realized USD `cost` on `(in_tok / 1e6, out_tok / 1e6)` yields **`R^2 = 1.000000` across all 12 models** (e.g., `gpt-5.2` = `$1.75 / $14.00`, `gpt-4o` = `$2.50 / $10.00`, `claude-3-haiku-20240307` = `$0.25 / $1.25`, `gemini-flash` = `$0.10 / $0.40`, `qwen3-235b-a22b-2507` = `$0.07 / $0.46`, `ministral-3-3b-2512` = `$0.10 / $0.10`).
- **Suitability:** Suitable for **real historical tariff replay** AND **`B1` (LODO across 18 domains) / `C1` cross-domain calibration** (includes `MMLUPro` 2,528, `OpenTDB` 887, `MedicalQA` 770, `QANTA` 644, `SuperGLUE` 443, `ArcMMLU` 396, `LiveCodeBench` 385, `NarrativeQA` 378, `Math` 364, `GeoBench` 330, `Ethics` 283, `WMT19` 256, `MusicTheoryBench` 221, `MMLU` 179, `ChessInstruct` 148, `FinQA` 74, `SocialiQA` 61, `GeoGraphyData` 45).

### 2.2 `xroutebench_memory_ts_compact.parquet` (`ulab-ai/xRouteBench`)
- **Models (18 identifiable real LLMs):** `cogito-v2-1-671b`, `deepseek-v3.1`, `gemma-2-9b-it`, `gpt-oss-120b`, `gpt-oss-20b`, `llama-3-8b-instruct-lite`, `llama-3.3-70b-instruct-turbo`, `llama-4-maverick`, `llama3-70b-instruct`, `mistral-7b-instruct-v0.3`, `mistral-small-3-24b-instruct`, `mixtral-8x22b-instruct-v0.1`, `mixtral-8x7b-instruct-v0.1`, `qwen2.5-7b-instruct`, `qwen2.5-7b-instruct-turbo`, `qwen3-coder-next`, `qwen3-next-80b-a3b-instruct`, `rnj-1-instruct`.
- **Domains & Official Splits:** `locomo` (1,199), `timeseries` (1,103 across 7 subtasks), `longmemeval` (378); official splits `train` (2,138) / `test` (542). Completely novel conversational memory, long-context memory, and time-series reasoning domains absent from all 14 existing datasets.
- **Cost & Token Integrity:** Realized USD `cost` computed via exact upstream provider pricing in `llm_candidates/train.parquet` (`in_tok` in `[229, 4690]`, `out_tok` in `[0, 1112]`, `cost` strictly `> 0` in `[1.205e-5, 0.00595375]`, `0` missing cells).
- **Suitability:** Suitable for **real historical tariff replay** AND **`B1` (LODO across 3 novel task families) / `C1` validation**.

---

## 3. Excluded Candidates Summary

- `ulab-ai/xRouteBench` (`llmrouter_generic`): Although wrapped prompts had `0` `prompt_hash`/`prefix200` collisions, inner-stem inspection (`[:120]`) matched `1,128 / 8,216` questions against existing benchmarks (`FusionBench`/`RouterBench`/`SPROUT`), and including it would breach the `5.0 MB` budget.
- `ulab-ai/xRouteBench` (`personalized`): Pairwise judge format only, not a multi-LLM matrix.
- `SinapisAI/RobustRouteBench` (`text`): 63 models with `cost_cny` and `latency_ms`, but lacks `in_tok`/`out_tok` (cannot support historical tariff replay) and carries `license: other`.
- `GL3MON/llmrouterbench-modernbert-embeddings` (`verified` / `swe-bench`): `34.78 MB` raw prompt text (up to `962 KB` per prompt) and `11 / 14` models have `cost == 0.0` (`out_tok == 0`) failure rows.
- `JoveMiracle/cf_router_clean5k`: Precomputed embeddings only.
- `BitRouterAI/benchmarks`, `linggm/RouterEval`, `dung621/RouterEval`, `vllm-sr/router-signal-suite`, `llm-blender/mix-instruct`, `jerryyan/routerbench-trajectories`, `codelion/optillm-router-dataset`: Multi-GB archives or missing complete multi-LLM score+token+cost matrices.

See full machine-readable audit in [fresh_benchmark_provenance_v3.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/data/fresh_benchmark_provenance_v3.json).
