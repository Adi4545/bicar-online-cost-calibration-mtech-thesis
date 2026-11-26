# Systematic 9-Layer Literature Search Log & PRISMA Funnel

**Execution Timestamp:** `2026-11-26T14:00:13+05:30`  
**Evidence Classification:** `OBSERVED` / `SOURCED` (programmatically retrieved from live OpenAlex, arXiv, and Crossref APIs; zero fabricated entries).

## 1. Honest Screening Funnel Counts
| Stage | Count | Verification Note |
|---|---:|---|
| Raw records discovered (OpenAlex + arXiv + Crossref) | 250 | Live HTTP 200 API queries |
| Exact title duplicates removed | 9 | Normalized alphanumeric title match |
| Unique titles screened | 241 | Screened for scope relevance |
| Abstracts directly retrieved & reviewed | 37 | Full arXiv API XML abstracts |
| Publications included in verified registry | 62 | Saved in `literature/literature_registry.csv` |
| Publications excluded (out-of-scope / redundant) | 179 | Off-topic or duplicate coverage |
| Inaccessible sources | 2 classes | Semantic Scholar API (HTTP 429); non-OA publisher full PDFs |

## 2. Executed Queries
| Source | Layer | Query | HTTP | Returned |
|---|---|---|---:|---:|
| OpenAlex | `L1_Foundational` | `bandits with knapsacks online primal dual budget pacing` | 200 | 25 |
| OpenAlex | `L2_Historical` | `online resource allocation non-stationary dual mirror descent` | 200 | 25 |
| OpenAlex | `L3_Current_Routing` | `multi-LLM routing cost quality Pareto RouterBench RouteLLM` | 200 | 25 |
| OpenAlex | `L3_Budget_Pacing` | `budget constrained online LLM routing primal dual knapsack` | 200 | 25 |
| OpenAlex | `L4_Contradictory` | `out-of-distribution overconfidence miscalibration neural shift` | 200 | 25 |
| OpenAlex | `L5_Equivalent` | `model cascades deferral abstention cost-aware inference LLM` | 200 | 25 |
| OpenAlex | `L6_OOD_Detection` | `Mahalanobis k-NN out-of-distribution text embeddings detection` | 200 | 25 |
| OpenAlex | `L7_Theses` | `thesis dissertation model routing cost-aware inference selective prediction` | 200 | 25 |
| OpenAlex | `L8_Reproducibility` | `LLM routing benchmark SPROUT RouterBench LLMRouterBench` | 200 | 6 |
| arXiv API | `Curated_Anchors_L1_L9` | `id_list (37 arXiv IDs)` | 200 | 37 |
| Crossref API | `Foundational_DOI_Verification` | `9 exact DOIs` | 200 | 7 |
