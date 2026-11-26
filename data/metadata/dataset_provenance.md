# Dataset Provenance & Artifact Registry — BiCaR Multi-LLM Routing Study

**Audit Agent:** Specialist Agent A17 (Data Provenance, EDA & Leakage Auditor)  
**Audit Date:** 2026-11-26  
**Project Root:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/`  
**Verification Method:** Live cryptographic SHA-256 verification via `python3 data/acquisition/download_verify.py --verify-only` (`ALL 5/5 DATASET ARTIFACTS VERIFIED`) and direct read-only inspection of all 5 local Parquet artifacts, `state/dataset_registry.json`, `data/metadata/sprout_pricing.json`, `data/acquisition/download_verify.py`, and `src/data/loaders.py`.

**Evidence Tag Convention:**
- `[OBSERVED]` — Directly measured from local Parquet files, cryptographic hashes, or source code execution on 2026-11-26.
- `[SOURCED]` — Verified from upstream repository metadata, official paper/codebase pricing tables, or HuggingFace/GitHub API snapshots recorded in `state/dataset_registry.json` and `data/metadata/sprout_pricing.json`.
- `[INFERRED]` — Analytical implication derived from `[OBSERVED]` and `[SOURCED]` facts.

---

## 1. Master Cryptographic Artifact Registry

All 5 local raw Parquet files under `data/raw/` passed exact SHA-256 verification against `state/dataset_registry.json` on 2026-11-26 `[OBSERVED]`:

| Benchmark | Local Artifact (`data/raw/`) | Exact Size (Bytes) | Exact SHA-256 Digest `[OBSERVED]` | Upstream Repo & Pinned Commit SHA `[SOURCED]` | License `[SOURCED]` |
|---|---|---:|---|---|---|
| **SPROUT-o3mini** | `sprout_o3mini_compact.parquet` | `25,268,225` (25.27 MB) | `feae58fba399427e49b565250f9cf3800ad36b6e80580d6bafcfb9657a19e8c2` | [`CARROT-LLM-Routing/SPROUT-o3mini`](https://huggingface.co/datasets/CARROT-LLM-Routing/SPROUT-o3mini) @ `d803149c187872f473013dc36e6b9e913ff84202` | Academic release (CARROT / SPROUT, arXiv:2502.03261; unspecified SPDX on HF card) |
| **RouterBench (0-shot)** | `routerbench_0shot_compact.parquet` | `12,400,811` (12.40 MB) | `7e9a4557ac552715be4b0855edcd1ddfddadd212430b78d0c93d627721723396` | [`withmartian/routerbench`](https://huggingface.co/datasets/withmartian/routerbench) (`routerbench_0shot.pkl`) @ `784021482c3f320c6619ed4b3bb3b41a21424fcb` | MIT (verified via GitHub API `withmartian/routerbench`) |
| **RouterBench (5-shot)** | `routerbench_5shot_compact.parquet` | `19,680,595` (19.68 MB) | `1af3b5c8d890d9d69827c0582be517255dddfc6370760843a5ea9a0a02794ced` | [`withmartian/routerbench`](https://huggingface.co/datasets/withmartian/routerbench) (`routerbench_5shot.pkl`) @ `784021482c3f320c6619ed4b3bb3b41a21424fcb` | MIT (verified via GitHub API `withmartian/routerbench`) |
| **AutoBench-2026-10 (Answers)** | `autobench_2026_answers.parquet` | `756,122` (0.76 MB) | `4a588e9f7d78847a8c83d759bdca5f60b4aced1c6192fcb7270895736b1dae14` | [`AutoBench/router-benchmark-2026-10`](https://huggingface.co/datasets/AutoBench/router-benchmark-2026-10) (`answers.parquet`) @ `fd62968b8c7ef21206098c19ac4f8d3db867c044` | CC-BY-4.0 |
| **AutoBench-2026-10 (Decisions)** | `autobench_2026_decisions.parquet` | `82,072` (0.08 MB) | `fa930effbc2bf868bc4cf3169af8bd4cbd56e9fbae9c418e5f96c1e64ba74285` | [`AutoBench/router-benchmark-2026-10`](https://huggingface.co/datasets/AutoBench/router-benchmark-2026-10) (`decisions.parquet`) @ `fd62968b8c7ef21206098c19ac4f8d3db867c044` | CC-BY-4.0 |

---

## 2. Benchmark-by-Benchmark Acquisition, Projection & Pricing Provenance

### 2.1 SPROUT-o3mini (`CARROT-LLM-Routing/SPROUT-o3mini`)

- **Upstream Source & Role:** Primary modern 14-LLM routing benchmark including the reasoning model `openai-o3-mini`, published alongside CARROT (arXiv:2502.03261) `[SOURCED]`. Used in Confirmatory Suite 1 (5-domain LODO), Suite 3A (API price shocks), Suite 4B (Pure-ID control), and Suite 5 (ablations including `with_o3mini` vs `without_o3mini`) `[OBSERVED]`.
- **Acquisition & Compact Projection (`data/acquisition/download_verify.py:74-194`):**
  - Each HuggingFace Parquet shard under `data/` (`train-*`, `validation-*`, `test-*`) was streamed into a temporary directory, hashed, parsed via PyArrow, and immediately deleted after projection to avoid storing ~580 MB of raw response and judge rationale strings `[OBSERVED]`.
  - **Retained Columns (`64` columns total, `43,288` raw rows) `[OBSERVED]`:**
    - Identifiers & metadata (8 columns): `key`, `official_split` (`train`/`validation`/`test`), `dataset` (20 fine-grained HF dataset IDs), `dataset_level` (MATH difficulty labels `Level 1`..`Level 5`, `Level ?`, or empty string for non-MATH), `dataset_idx`, `prompt`, `domain` (6 canonical coarse domains), `prompt_hash` (first 16 hex chars of SHA-256 over UTF-8 prompt string).
    - Per-model metrics (`14 models × 4 = 56` columns): `score__{m}`, `in_tok__{m}`, `out_tok__{m}`, `cost__{m}`.
  - **Dropped Columns:** Model-generated completion text (`response`) and judge rationale text (`judge_response`), neither of which is available ex-ante before routing `[OBSERVED]`.
- **Exact Pricing Schedule Provenance (`data/metadata/sprout_pricing.json`):**
  - **Source:** Official CARROT repository (`https://github.com/somerstep/CARROT`, `demo/router.py` lines 97–106, commit SHA `970436bbae122eb8fe8f0a4e902ec26ebe0b6f6d`, cross-checked against arXiv:2502.03261) `[SOURCED]`.
  - **Exact Realized Cost Formula (`download_verify.py:127`):**
    $$\text{cost\_usd}(x, m) = \frac{\text{num\_input\_tokens}(x, m) \cdot p_{\text{in}}(m) + \text{num\_output\_tokens}(x, m) \cdot p_{\text{out}}(m)}{1{,}000{,}000}$$

| Model ID (14 Models) `[SOURCED]` | Input Price (USD / 1M tokens) | Output Price (USD / 1M tokens) | Out/In Price Ratio |
|---|---:|---:|---:|
| `wxai-llama-3-2-1b-instruct` | 0.06 | 0.06 | 1.0x |
| `wxai-llama-3-2-3b-instruct` | 0.06 | 0.06 | 1.0x |
| `wxai-granite-3-2b-instruct-8k-max-tokens` | 0.10 | 0.10 | 1.0x |
| `openai-gpt-4o-mini` | 0.15 | 0.60 | 4.0x |
| `wxai-granite-3-8b-instruct-8k-max-tokens` | 0.20 | 0.20 | 1.0x |
| `wxai-llama-3-1-8b-instruct` | 0.20 | 0.20 | 1.0x |
| `wxai-mixtral-8x7b-instruct-v01` | 0.60 | 0.60 | 1.0x |
| `aws-titan-text-premier-v1` | 0.50 | 1.50 | 3.0x |
| `wxai-llama-3-1-70b-instruct` | 0.90 | 0.90 | 1.0x |
| `wxai-llama-3-3-70b-instruct` | 0.90 | 0.90 | 1.0x |
| `openai-o3-mini` | 1.10 | 4.40 | 4.0x |
| `openai-gpt-4o` | 2.50 | 10.00 | 4.0x |
| `wxai-llama-3-405b-instruct` | 3.50 | 3.50 | 1.0x |
| `aws-claude-3-5-sonnet-v1` | 3.00 | 15.00 | 5.0x |

- **Coarse Domain Mapping (`download_verify.py:139-161`) `[OBSERVED]`:** Maps 20 fine `dataset` strings into 6 canonical domains: `OpenHermes` (1 subdataset), `MMLU-Pro` (1), `MATH` (2: `lighteval/MATH/all`, `lighteval/MATH/all/test`), `RAGBench` (12 subdatasets under `rungalileo/ragbench/*`), `MuSR` (3 subdatasets under `TAUR-Lab/MuSR*`), and `GPQA` (1: `Idavidrein/gpqa/gpqa_extended`).
- **Loader Cleaning (`src/data/loaders.py:60-111`) `[OBSERVED]`:** Drops rows with non-finite scores/costs (`0` dropped), deduplicates exact `prompt_hash` keeping first occurrence (`276` dropped -> `43,012` clean rows), clips `Q` to `[0, 1]` and `C` to `[0, inf)`.

---

### 2.2 RouterBench 0-shot & 5-shot (`withmartian/routerbench`)

- **Upstream Source & Role:** Canonical 11-LLM routing benchmark (`withmartian/routerbench`, MIT license; Hu et al., 2024) `[SOURCED]`. `routerbench_0shot_compact.parquet` is used in Confirmatory Suite 2 (5-domain LODO), Suite 3A (API price shocks), Suite 4B (Pure-ID control), and Suite 5 (ablations). Paired `0shot -> 5shot` alignment is used in Suite 4A (Theorem 1A uniform-shift control) `[OBSERVED]`.
- **Acquisition & Compact Projection (`data/acquisition/download_verify.py:197-329`):**
  - Downloaded `routerbench_0shot.pkl` (~99.6 MB raw) and `routerbench_5shot.pkl` (~171.1 MB raw) into temporary storage, projected away verbose model completion strings while retaining exact prompt text, metadata, per-model scores, and upstream `|total_cost` (USD) columns `[OBSERVED]`.
  - List-typed prompts in upstream pickles were deterministically normalized via `"\n".join(str(x) for x in p)` (`download_verify.py:228-231`) `[OBSERVED]`.
  - **Retained Schema (`27` columns total in both variants) `[OBSERVED]`:**
    - Identifiers & metadata (5 columns): `sample_id`, `eval_name` (86 fine sub-evaluations), `prompt`, `prompt_hash` (16-hex SHA-256 prefix), `domain` (28 intermediate domains from `rb_family`).
    - Per-model metrics (`11 models × 2 = 22` columns): `score__{m}`, `cost__{m}`.
  - **11 Models `[OBSERVED]`:** `WizardLM/WizardLM-13B-V1.2`, `claude-instant-v1`, `claude-v1`, `claude-v2`, `gpt-3.5-turbo-1106`, `gpt-4-1106-preview`, `meta/code-llama-instruct-34b-chat`, `meta/llama-2-70b-chat`, `mistralai/mistral-7b-chat`, `mistralai/mixtral-8x7b-chat`, `zero-one-ai/Yi-34B-Chat`.
- **Canonical Domain Consolidation (`src/data/loaders.py:149-159`) `[OBSERVED]`:** Consolidates the 28 intermediate `domain` labels into 10 canonical families for LODO evaluation:
  - `grade-school-math` -> `GSM8K`
  - All 16 `chinese*` / `Chinese*` sub-tasks -> `Chinese-Eval`
  - `consensus_summary`, `bias_detection`, `abstract2title`, `accounting_audit` -> `Enterprise-NLP`
  - Preserved directly: `MMLU`, `HellaSwag`, `ARC-Challenge`, `Winogrande`, `MBPP`, `MT-Bench`, and the 3-row upstream residual `test` (`test-match`).
- **Loader Cleaning (`src/data/loaders.py:114-178`) `[OBSERVED]`:**
  - `0shot`: `36,497` raw -> `0` NaN dropped -> `16` duplicate `prompt_hash` dropped -> `36,481` clean rows.
  - `5shot`: `36,511` raw -> `28` NaN rows dropped (all in `ARC-Challenge`, eliminating all `14` duplicate `sample_id`s) -> `14` duplicate `prompt_hash` dropped -> `36,469` clean rows.

---

### 2.3 AutoBench-2026-10 (`AutoBench/router-benchmark-2026-10`)

- **Upstream Source & Role:** External October-2026 frontier router benchmark (`CC-BY-4.0`) evaluating 20 frontier 2026 LLMs across 252 prompts and 7 commercial/open routing systems (`decisions.parquet`) `[SOURCED]`. Used in Suite 3B as an external modern-model API price-shock validation `[OBSERVED]`.
- **Acquisition (`data/acquisition/download_verify.py:332-359`):** Downloaded verbatim (zero projection or modification) from HuggingFace commit `fd62968b8c7ef21206098c19ac4f8d3db867c044` `[OBSERVED]`.
- **Exact Local Parquet Schemas `[OBSERVED]`:**
  - `autobench_2026_answers.parquet` — Shape `(5040, 8)` (`252` unique `prompt_id` × `20` models). Columns: `prompt_id`, `model`, `answer`, `score`, `score_sd`, `n_judges`, `cost`, `judges_json`. **All 8 columns are stored as string (`object`) dtype in upstream Parquet**, requiring `pd.to_numeric(..., errors="coerce")` prior to numerical analysis (`107` rows encode missing scores as empty string `""`).
  - `autobench_2026_decisions.parquet` — Shape `(7046, 11)`. Columns: `pass`, `subject`, `group`, `method`, `prompt_id`, `selected_model`, `scored`, `score`, `cost`, `delta_hit_signal`, `hole_reason`. **All 11 columns are stored as string (`object`) dtype in upstream Parquet**.
- **CRITICAL UPSTREAM LIMITATION DISCLOSURE `[OBSERVED]`:**
  - **Raw prompt text is intentionally omitted from the upstream `AutoBench/router-benchmark-2026-10` release** (neither `answers.parquet` nor `decisions.parquet` contains a prompt text column; only opaque `prompt_id` identifiers of the form `q-corpus-1/<subcorpus>/<idx>` and model response strings `answer` are shipped).
  - **Consequence `[INFERRED]`:** Ex-ante text featurization (`PromptFeaturizer`) cannot be executed on AutoBench-2026-10 without leaking post-call `answer` text. Therefore, AutoBench-2026-10 is strictly restricted to non-text prior-calibrated mid-stream price-shock evaluation (Suite 3B) and is never used for LODO text-featurized routing claims.

---

## 3. Reproducibility & Verification Commands

To re-verify cryptographic integrity of all 5 local artifacts against `state/dataset_registry.json`:
```bash
python3 data/acquisition/download_verify.py --verify-only
```
Observed output on 2026-11-26 `[OBSERVED]`:
```text
VERIFIED sprout_o3mini        sha256=feae58fba399427e... bytes=25268225
VERIFIED routerbench_0shot    sha256=7e9a4557ac552715... bytes=12400811
VERIFIED routerbench_5shot    sha256=1af3b5c8d890d9d6... bytes=19680595
VERIFIED autobench_answers    sha256=4a588e9f7d78847a... bytes=756122
VERIFIED autobench_decisions  sha256=fa930effbc2bf868... bytes=82072
ALL 5/5 DATASET ARTIFACTS VERIFIED.
```
