# DARS DROP-800 replay input

The prepared panel contains **200 training queries and 566 test queries**, with one recorded score and USD charge for each of six candidate models. It supports 300-query streams without recycling test prompts. The training and test sets contain 195 and 519 distinct normalized passage groups, respectively. Use `canonical_group` for the validation split and for any passage-level uncertainty analysis.

## Source and deterministic selection

The source is `AIGNLAI/DARS` revision `d7bdd3638d263986f32ee928a19e0e2868e69bab`, configuration `drop-800`. Its dataset card names `ucinlp/drop`, upstream training and validation, and a seed-42 sample of 800 questions. The published DARS train/test split is retained, except for the exclusions below. The dataset includes repeated rewrites and decoder settings per original question. [DARS dataset card](https://huggingface.co/datasets/AIGNLAI/DARS/blob/main/README.md) · [Pinned source revision](https://huggingface.co/datasets/AIGNLAI/DARS/commit/d7bdd3638d263986f32ee928a19e0e2868e69bab) · [DROP source](https://huggingface.co/datasets/ucinlp/drop)

| DARS split | Selection per original query and model | Records in source | Selected cells before exclusions |
|---|---|---:|---:|
| Train | Rewrite 0, decode 0, temperature 0.7 | 30,000 | 1,200 |
| Test | Original wording, low-temperature decode, temperature 0.2 | 21,600 | 3,600 |

The archive contains no original-wording training label at the chosen test temperature. The panel therefore evaluates transfer from rewritten, higher-temperature training observations to original, lower-temperature test observations. All selected calls use `top_p=0.95` and `max_tokens=512`. The router input combines the stored passage and the exact stored question wording for the selected record. It includes no answer, generated text, cost, or score as a feature. Choice of rewrite and decoder is fixed across models and independent of outcomes and costs. The retained quality is DROP F1 in [0,1], rather than binary accuracy or the separate exact-match field.

## Split integrity

The release has disjoint query IDs, but 30 normalized passages occur on both sides. All 33 affected test queries are removed. One additional test query duplicates a normalized original passage–question pair, so the lexicographically smaller `query_id` is retained. The prepared input has disjoint passage and query groups across splits and unique full normalized observed prompts. Normalization is Unicode NFKC, casefolding, and collapse of whitespace. `prompt_hash` hashes presented text and `canonical_prompt_hash` hashes the normalized original passage/question pair. `canonical_group` hashes only the passage, preserving the dependence between different questions about the same text.

The overlap check covers the seven prompt-bearing Parquet inputs available locally from earlier work, including the five files in the repair checkout and two additional FusionBench files. It found zero exact normalized full-prompt matches and zero matches for the first 120 normalized characters of a candidate passage within a prior prompt. The recorded individual checks are in `dars_drop_local_overlap.json`. The repository's benchmark provenance report and reviewed earlier benchmark lists do not identify DROP as an evaluated panel. Prompt-level historical exposure remains unverified for legacy input archives which were absent from the workspace, and a normalized prefix check cannot exclude sufficiently rewritten overlap or upstream LLM training exposure. [BiCaR provenance audit](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/9514d571/omega_inf_v4/reports/dataset_provenance_audit_v4.md)

## Recorded charges and reproducibility

Every chosen source row has a finite positive archived USD cost that equals its `usage.cost`, positive prompt/completion/total token counts, a distinct OpenRouter response ID, and finite F1 in [0,1]. `cost__*` passes this recorded amount through as dollars. The protocol adds no local token-price formula, cache discounts, or synthetic charges. The published schema omits a cache-use breakdown. The amounts are historical charges under the archive's generation protocol and do not represent current price quotes, a new invoice, or an independent production receipt audit. [DARS cost convention](https://huggingface.co/datasets/AIGNLAI/DARS/blob/main/README.md) · [OpenRouter response usage](https://learn.openrouter.ai/courses/first-request/read-the-response)

| File | SHA-256 |
|---|---|
| `dars_drop_train.jsonl` | `e6277308376e877c069af8f6737fed302f096769e262379e5681a430f5f678c4` |
| `dars_drop_test.jsonl` | `8c06cc332a04982e582a26a6a98f646bc7269567ed641ce6b0a14131e4fd2e06` |
| `dars_drop_metadata.json` | `f69cc58c28c2e396bcdeb0b035293f2dec0a9e08e2604b4fa76b0b63bee78827` |
| `dars_drop_prepared.parquet` | `65ac46f6757a3735c1386be4c249f7b1ca14335778a7802b6cb341c0a640b2ca` |

From the workspace root run `python reconfirm/prepare_dars_drop.py --source reconfirm/candidates --output reconfirm/candidates` with Python 3.12 and PyArrow. The script verifies input bytes, checks completeness and provenance, and emits the Parquet and `dars_drop_preparation.json`. Dataset reuse inherits upstream licenses and terms. The script reads cached records and performs no inference or live API calls.
