# Comprehensive 16-Dataset Provenance, Token-Cap, Overlap & Split-Exposure Audit (`omega_inf_v4`)

**Role:** Dataset Provenance & Contamination Auditor (Div G Roles 31, 32, 35)  
**Audit Date:** `2026-11-27`  
**Verification Method:** Direct Python inspection (`VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`) of all **16** data files on disk across `data/raw/*` (8), `path_b/data/*` (3), `omega_inf_v2/data/*` (3), and `omega_inf_v3/data/*` (2), cross-checked against [dataset_registry.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/state/dataset_registry.json), [fresh_benchmark_provenance.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/data/fresh_benchmark_provenance.json), [sealed_benchmark_provenance.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/data/sealed_benchmark_provenance.json), [fresh_benchmark_provenance_v3.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/data/fresh_benchmark_provenance_v3.json), and experiment scripts in `path_b/`, `omega_inf_v2/`, and `omega_inf_v3/`.

---

## 1. Master Inventory of All 16 Existing Datasets

| # | Local Path | Origin Stage | Bytes (`sha256[:16]`) | Shape `(R, C)` | Models ($M$) | Domains | Upstream Source & Commit SHA | License |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | [sprout_o3mini_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/data/raw/sprout_o3mini_compact.parquet) | `main` | `25,268,225` (`feae58fba399427e`) | `(43288, 64)` | `14` | `6` | `CARROT-LLM-Routing/SPROUT-o3mini` (`d803149c...`) | Academic release (unspecified SPDX on HF card) |
| 2 | [routerbench_0shot_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/data/raw/routerbench_0shot_compact.parquet) | `main` | `12,400,811` (`7e9a4557ac552715`) | `(36497, 27)` | `11` | `28` *(10 canonical)* | `withmartian/routerbench` (`78402148...`) | `MIT` |
| 3 | [routerbench_5shot_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/data/raw/routerbench_5shot_compact.parquet) | `main` | `19,680,595` (`1af3b5c8d890d9d6`) | `(36511, 27)` | `11` | `28` *(10 canonical)* | `withmartian/routerbench` (`78402148...`) | `MIT` |
| 4 | [fusionbench_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/data/raw/fusionbench_compact.parquet) | `main` | `2,849,221` (`268d666fdf796b0d`) | `(6286, 123)` | `20` | `14` | `ulab-ai/FusionBench` (`train/`, `3ccab482...`) | Academic release (unspecified SPDX on HF card) |
| 5 | [autobench_2026_answers.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/data/raw/autobench_2026_answers.parquet) | `main` | `756,122` (`4a588e9f7d78847a`) | `(5040, 8)` | `20` *(long)* | `—` | `AutoBench/router-benchmark-2026-10` (`fd62968b...`) | `CC-BY-4.0` |
| 6 | [autobench_2026_decisions.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/data/raw/autobench_2026_decisions.parquet) | `main` | `82,072` (`fa930effbc2bf868`) | `(7046, 11)` | `28` *(methods)* | `—` | `AutoBench/router-benchmark-2026-10` (`fd62968b...`) | `CC-BY-4.0` |
| 7 | [autobench_2026_matrix.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/data/raw/autobench_2026_matrix.parquet) | `main` | `446,326` (`a3e6b4891c67c322`) | `(5428, 12)` | `33` *(long; 20 dense)* | `—` | `AutoBench/router-benchmark-2026-10` (`fd62968b...`) | `CC-BY-4.0` |
| 8 | [autobench_2026_questions.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/data/raw/autobench_2026_questions.csv) | `main` | `298,329` (`c09fff8818218333`) | `(252, 11)` | `0` *(prompts)* | `10` (`topic`) | `AutoBench/router-benchmark-2026-10` (`fd62968b...`) | `CC-BY-4.0` |
| 9 | [fusionbench_partial_test_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/data/fusionbench_partial_test_compact.parquet) | `path-b-research` | `383,629` (`1571eb595d975a24`) | `(661, 123)` | `20` | `14` | `ulab-ai/FusionBench` (`partial_test/`, `3ccab482...`) | Academic release (unspecified SPDX on HF card) |
| 10 | [llmrouter_qa_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/data/llmrouter_qa_compact.parquet) | `path-b-research` | `483,135` (`208fb64ac05070bd`) | `(6313, 36)` | `5` | `3` | `luisrui/LLMRouter-QA-Bench` (`5c2f6ad3...`) | Unspecified on HF card |
| 11 | [llmrouter_qa_multihop_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/data/llmrouter_qa_multihop_compact.parquet) | `path-b-research` | `379,651` (`2912df1ab24ab865`) | `(4036, 36)` | `5` | `2` | `luisrui/LLMRouter-QA-Bench` (`5c2f6ad3...`) | Unspecified on HF card |
| 12 | [fusionbench_think_test_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/data/fusionbench_think_test_compact.parquet) | `omega-adaptive-discovery` | `150,902` (`39724718091ec107`) | `(126, 123)` | `20` | `6` | `ulab-ai/FusionBench` (`partial_test/*_think`, `3ccab482...`) | Academic release (unspecified SPDX on HF card) |
| 13 | [llmrouterbench_frontier_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/data/llmrouterbench_frontier_compact.parquet) | `omega-adaptive-discovery` | `2,509,202` (`7ddbdd0b38011219`) | `(4303, 45)` | `10` | `5` | `GL3MON/llmrouterbench-modernbert-embeddings` (`634ce792...` from `NPULH/LLMRouterBench`) | `MIT` |
| 14 | [llmrouterbench_winogrande_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/data/llmrouterbench_winogrande_compact.parquet) | `omega-adaptive-discovery` | `347,000` (`8f25af2fc97cd9ae`) | `(1267, 49)` | `11` | `1` | `GL3MON/llmrouterbench-modernbert-embeddings` (`634ce792...` from `NPULH/LLMRouterBench`) | `MIT` |
| 15 | [r2bench_routerarena_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/data/r2bench_routerarena_compact.parquet) | `omega-bottleneck-v3` | `2,529,617` (`2a83b63849ccc9a3`) | `(8392, 52)` | `12` | `18` *(36 fine)* | `JiaqiXue/R2-Bench-RouterArena` (`3c3e133d...`) | Academic / Research (`LICENSE_NOTE.md`) |
| 16 | [xroutebench_memory_ts_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/data/xroutebench_memory_ts_compact.parquet) | `omega-bottleneck-v3` | `2,372,634` (`9c61ab8e60d6a13a`) | `(2680, 77)` | `18` | `3` *(9 fine)* | `ulab-ai/xRouteBench` (`ea4b6e1b...`) | `MIT` |

*(Note: `autobench_2026_matrix.parquet` reports `33` unique `model` strings because `20` models form the dense 252-question matrix alongside `13` partial/upstream rows, matching `autobench_2026_answers.parquet` `20` dense models.)*

---

## 2. Exact Domain Distributions, Official Splits, Token Ranges & Generation Caps

| # | Dataset | Exact Domain Counts (`total rows`) | Official Splits | Token Availability (`in_tok` / `out_tok` range) | Directly Observed Exact & `±8` Token-Cap Hits |
|---:|---|---|---|---|---|
| 1 | **SPROUT-o3mini** | `OpenHermes` 18,859; `MMLU-Pro` 11,745; `MATH` 9,651; `RAGBench` 1,827; `MuSR` 730; `GPQA` 476 (`43,288`, `43,012` unique prompts) | `train` 30,301 / `test` 6,494 / `validation` 6,493 | `in [5, 21014]` / `out [0, 8197]` | **`8196` exact: `11,119`** (`8192` exact: `138`; `±8` of `8192`: `11,371`; `1024` exact: `84`) |
| 2 | **RouterBench-0shot** | `MMLU` 14,042; `HellaSwag` 10,042; `grade-school-math` 7,450; `ARC-Challenge` 1,470; `Winogrande` 1,267; `MBPP` 427; `Chinese-Eval` (`16` tags) 751; `Enterprise-NLP` (`4` tags) 931; `MT-Bench` 80; `test` 3 (`36,497`, `36,481` unique) | `None` | **None** (`0` token cols; `cost__*` only) | `N/A` |
| 3 | **RouterBench-5shot** | Same as 0-shot except `ARC-Challenge` 1,484 (`36,511`, `36,469` clean) | `None` | **None** (`0` token cols; `cost__*` only) | `N/A` |
| 4 | **FusionBench (train)** | `math` 504; `trivia_qa` 500; `squad` 500; `hellaswag` 500; `openbook_qa` 500; `commonsense_qa` 500; `arc_challenge` 500; `boolq` 500; `mmlu` 500; `gsm8k` 500; `natural_qa` 427; `gpqa` 400; `mbpp` 335; `human_eval` 120 (`6,286`) | `None` | `in [6, 1139]` / `out [1, 2275]` (+ `p_in`/`p_out`) | `1024` exact: `30` (`±8`: `292`) |
| 5–8 | **AutoBench-2026-10** | `10` DDC `topic`s (`252` questions): History 34, Agentic 32, Language 31, Science 31, Social Science 27, Arts 26, CS 22, Tech 19, Lit 16, Psych 14 | `None` | `matrix.parquet` only: `in [0, 3102]` / `out [0, 63798]` + `reasoning_tokens` | `out±8`: `1024`: 32, `2048`: 12, `4096`: 3, `8192`: 2, `8196`: 1 |
| 9 | **FusionBench PartialTest** | `math` 56; `natural_qa` 50; `trivia_qa` 50; `gsm8k` 50; `commonsense_qa` 50; `hellaswag` 50; `openbook_qa` 49; `mmlu` 48; `arc_challenge` 48; `boolq` 47; `human_eval` 44; `gpqa` 41; `mbpp` 41; `squad` 37 (`661`) | `None` (`partial_test`) | `in [8, 2922]` / `out [1, 1677]` (+ `p_in`/`p_out`) | `1024` exact: `3` (`±8`: `35`) |
| 10 | **LLMRouter-QA** | `popqa` 4,212; `nq` 1,244; `hotpotqa` 857 (`6,313`) | `train` 2,978 / `test` 3,335 | `in [4, 144]` / `out [4, 512]` (+ `p_in`/`p_out`) | `0` near `>=1024` (upstream `512`-token cap on some responses) |
| 11 | **LLMRouter-QA-MultiHop** | `musique` 3,911; `bamboogle` 125 (`4,036`) | `train` 1,599 / `test` 2,437 | `in [4, 91]` / `out [8, 512]` (+ `p_in`/`p_out`) | `0` near `>=1024` (`512` ceiling) |
| 12 | **FusionBench ThinkTest** | `trivia_qa` 50; `natural_qa` 50; `gsm8k` 13; `math` 10; `arc_challenge` 2; `openbook_qa` 1 (`126`) | `None` (`partial_test`) | `in [16, 126]` / `out [1, 1551]` (+ `p_in`/`p_out`) | `out±8` of `1024`: `7` |
| 13 | **LLMRouterBench-Frontier** | `mmlupro` 2,911; `simpleqa` 500; `hle` 488; `arc-agi` 349; `aime` 55 (`4,303`) | `test` 4,303 | `in [10, 16563]` / `out [1, 66189]` | **`65536` exact: `201`** (`±8`: `213`); `1024`: 10; `2048`: 6; `tot~8192`: 8 |
| 14 | **LLMRouterBench-WinoGrande** | `winogrande` 1,267 (`1,267`) | `validation` 1,267 | `in [113, 202]` / `out [35, 32648]` | **Context-window caps (`in+out±8`):** `32768`: `205`, `16384`: `137`, `8192`: `106` |
| 15 | **R2-Bench-RouterArena** | `MMLUPro` 2,528; `OpenTDB` 887; `MedicalQA` 770; `QANTA` 644; `SuperGLUE` 443; `ArcMMLU` 396; `LiveCodeBench` 385; `NarrativeQA` 378; `Math` 364; `GeoBench` 330; `Ethics` 283; `WMT19` 256; `MusicTheoryBench` 221; `MMLU` 179; `ChessInstruct` 148; `FinQA` 74; `SocialiQA` 61; `GeoGraphyData` 45 (`8,392`) | `None` | `in [43, 3334]` / `out [0, 2048]` | **`2048` exact: `477`** (`±8`: `478`); `1024±8`: `17` |
| 16 | **xRouteBench-MemoryTS** | `locomo` 1,199; `timeseries` 1,103 (7 subtasks); `longmemeval` 378 (`2,680`) | `train` 2,138 / `test` 542 | `in [229, 4690]` / `out [0, 1112]` | `1024±8`: `5` |

### Critical Token-Cap Confounding Findings
1. **R2-Bench (`2048` Output Cap):** `out_tok` hard-caps at `2048.0`, with `477` exact `2048`-token hits (`478` within `[2040, 2048]`). Truncated completions inflate apparent negative `out_tok`-vs-`score` correlations and truncate long reasoning chains.
2. **SPROUT (`8192 / 8196` Output Cap):** `11,119` cells hit exact `8196` (`8192 + 4` chat template tokens) and `138` hit exact `8192` (`11,371` within `±8`), explaining why `v3 D2` observed a `35%` drop in negative partial correlation once capped cells were removed.
3. **Frontier (`65536` Output Cap) & WinoGrande (`8192/16384/32768` Context Caps):** `Frontier` has `201` exact `65536`-token ceiling hits (`glm-4.6`, `gemini-2.5-flash`), while `WinoGrande` exhibits `448` total-token context-window truncations (`8192`: 106, `16384`: 137, `32768`: 205), driving `51%` of its raw negative correlation (`94%` for `DeepSeek-R1-Distill-Qwen-7B`).

---

## 3. Exhaustive Pairwise Prompt-Overlap Verification (All 16 Datasets)

Direct pairwise comparison across all prompt-bearing files on `prompt_hash`, normalized `prefix200`, and stripped `stem120` (stripping trailing `"Let's think step by step"`):

| Dataset Pair | `prompt_hash` | `prefix200` | `stem120` | Provenance Explanation |
|---|---:|---:|---:|---|
| `routerbench_0shot` $\leftrightarrow$ `routerbench_5shot` | `9,665` | `1,360` | `1,092` | Paired `0->5`-shot variants of the same benchmark; `GSM8K`, `MBPP`, `Chinese-Eval`, `Enterprise-NLP`, and `MT-Bench` prompts are un-wrapped identically across both files. |
| `fusionbench_partial_test` $\leftrightarrow$ `fusionbench_think_test` | `0` | `0` | **`122`** | `think_test` contains CoT-suffixed variants of `partial_test` questions whose stems are `<200` chars (`4` `<200`-char stems also match `fusionbench_compact` train at `stem120`: `fusionbench_compact <-> partial_test = 4`, `fusionbench_compact <-> think_test = 1`). |
| `r2bench_routerarena` vs. ALL other 15 files | **`0`** | **`0`** | **`0`** | Completely disjoint external benchmark (`0/0/0`). |
| `xroutebench_memory_ts` vs. ALL other 15 files | **`0`** | **`0`** | **`0`** | Completely disjoint external benchmark (`0/0/0`). |
| All other prompt-bearing pairs (`SPROUT`, `LLMRouter-QA`, `MultiHop`, `Frontier`, `WinoGrande`, `AutoBench questions`) | **`0`** | **`0`** | **`0`** | Clean cross-benchmark separation (`28` `origin_query` collisions already purged from `Frontier` in `v2`). |

---

## 4. Exact Split Exposure Ledger (`main` / `path_b` / `v2` / `v3`) vs. Untouched Splits for `v4`

| Benchmark | Previously Exposed in Dev (`split_seed=101` / `Dev25`) | Previously Exposed in Eval (`path_b`, `v2`, `v3`) | Truly **Untouched / Clean Sealed** Splits & Domains Available for `v4` |
|---|---|---|---|
| **SPROUT-o3mini** | `RAGBench` LODO `split_seed=101` (`main`, `path_b`, `v2`, `v3 D1..D4`); `MMLU-Pro`/`MuSR` in `main` | `{202, 303}` `RAGBench` LODO & ID (`path_b PB1/PB2`, `v2 EV1/EV2/EV5`, `v3 EV3A`); `OpenHermes`, `MATH`, `GPQA` LODO in `main` | **NONE** at dataset/seed level (`{202, 303}` already evaluated in `v2`/`v3` — classify as **Previously Evaluated Non-Dev**, NEVER "sealed"!). |
| **RouterBench-0shot/5shot** | `MBPP` LODO `split_seed=101` (`main`, `path_b`, `v2`, `v3 D1..D4`); `ARC-Challenge`/`Chinese-Eval` in `main` | `{202, 303}` `MBPP` LODO & ID (`PB1`, `v2 EV1/EV5`, `v3 EV3B`); `0->5`-shot (`PB1`, `main`) | **Untouched LODO domains** (never used as `v2`/`v3` LODO targets): `HellaSwag` (`10,042`), `MMLU` (`14,042`), `grade-school-math` (`7,450`), `Winogrande` (`1,267`), `Enterprise-NLP` (`931`). |
| **FusionBench (train)** | `math` LODO `split_seed=101` (`v3 D1/D2`); `5` LODO domains in `main`/`rescue`/`PB3` | Retrospective `PB3`, `v2 EV2C/EV3C` source train (`partial_test`/`think_test` targets) | Use strictly as `id_train` source or unused LODO domains (`commonsense_qa`, `boolq`, `openbook_qa`, `arc_challenge`). |
| **FusionBench PartialTest** (`661 × 20`) | **0% Dev Exposed** | Evaluated in `PB4D` (`seed=101`) and `v2 EV2C`; **NOT used in `v3`** | **Untouched in `v3`**, clean official `partial_test` split (note `122/126` stem overlap with `think_test` and `4` `stem120` overlaps with `fusionbench_compact`). |
| **FusionBench ThinkTest** (`126 × 20`) | **0% Dev Exposed** | Evaluated in `v2 EV3C` only (`6` domains) | Untouched in `v3`, but tiny (`126` rows) and shares `122` stems with `partial_test`. |
| **AutoBench-2026-10** | `Dev25` (`seed=101` 50/25/25) in `main`, `v2`, `v3 D1..D4` | `Sealed25` (`seed=101` final 25%) & `NonDev35` `{202, 303}` in `v2 EV4A`, `v3 EV4A` | **Previously Evaluated** (`Sealed25` was evaluated in `v2 EV4A` and `v3 EV4A` — disclose honestly). |
| **LLMRouter-QA & MultiHop** | **0% Dev Exposed** | Evaluated in `PB4A/B/C` & `v2 EV2B` (`{202, 303}`); **NOT used in `v3`** | Untouched in `v3`; `official_split` `test` (`3,335` / `2,437`). |
| **LLMRouterBench-Frontier** | `Dev25` (`seed=101`) & `hle` LODO (`101`) in `v3 D1..D4` | `v2 EV3A/EV4B/EV5`, `v3 EV2A/EV2B` (all 5 domains LODO `seed=202`), `v3 EV4B` (`hle`), `v3 EV5` (`heldout25`) | `split_seed=303` LODO on `mmlupro`, `simpleqa`, `arc-agi`, `aime` (disclose prior `v2`/`v3` `seed=202` exposure!). |
| **LLMRouterBench-WinoGrande** | `Dev25` (`seed=101`) in `v3 D2` | `v2 EV3B` (`{202, 303}`), `v3 EV2C` (`heldout25`, `T=600`) | **Previously Evaluated** (`heldout25` & `{202, 303}` already evaluated). |
| **R2-Bench-RouterArena** (`8,392 × 12`) | **0% Dev Exposed** (`v3` dev never touched it) | `v3 EV1A` (`split_seed=202` ID + **4** LODO domains: `MMLUPro`, `OpenTDB`, `MedicalQA`, `QANTA`); `v3 EV4C` & `EV5` (`seed=202` ID) | **14 COMPLETELY UNTOUCHED LODO DOMAINS** (`SuperGLUE` 443, `ArcMMLU` 396, `LiveCodeBench` 385, `NarrativeQA` 378, `Math` 364, `GeoBench` 330, `Ethics` 283, `WMT19` 256, `MusicTheoryBench` 221, `MMLU` 179, `ChessInstruct` 148, `FinQA` 74, `SocialiQA` 61, `GeoGraphyData` 45) + `split_seed=303` ID! |
| **xRouteBench-MemoryTS** (`2,680 × 18`) | **0% Dev Exposed** (`v3` dev never touched it) | `v3 EV1B` (`split_seed=202` ID + `locomo`, `longmemeval`, `timeseries` random LODO splits) | **Official `test` split (`542` rows) & `split_seed=303` LODO** (disclose `split_seed=202` prior `v3 EV1B` evaluation). |
