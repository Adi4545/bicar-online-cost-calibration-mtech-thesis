# Second-trace confirmation: Azure LLM Inference 2024

**File to open in Colab:** `second_trace_calibration.ipynb`

This is a fresh-data confirmation of the BurstGPT cost-calibration study on a *second* public LLM request trace. Nothing under `lstm_calibration/`, `tcn_calibration/`, or `adaptive_repair/` is modified.

## Trace (verified)

- **Azure LLM Inference Dataset 2024** (DynamoLLM / HPCA 2025). One-week sample, 10–19 May 2024, two production services (Conversation and Code).
- Official docs: https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md
- Official downloads (GitHub Release `dataset-llm-2024`):
  - Conversation (1,135,195,393 bytes): https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv
  - Code (691,989,454 bytes): https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv
- **License:** CC BY 4.0 — https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE
- Cite Stojkovic, Zhang, Goiri, Torrellas, Choukse, “DynamoLLM: Designing LLM Inference Clusters for Performance and Energy Efficiency”, HPCA 2025 (arXiv:2408.00741).
- Schema (verified on the official files): `TIMESTAMP`, `ContextTokens`, `GeneratedTokens`. No model names and no prompt text. Conversation starts 2024-05-12; Code starts 2024-05-10 (both UTC).

**Mapping (stated, not claimed identity):** Conversation → ChatGPT / gpt-3.5-turbo 2023 list price; Code → GPT-4 8k 2023 list price. Same prices as the BurstGPT study.

**Costs are estimated:** tokens × those list prices. They are not invoices.

## What it replays

Frozen BurstGPT configs, fitted only on this trace’s chronological train split (early-stop on validation):

- NoCalib; per-model EWMA with **α = 0.1** (BurstGPT-selected)
- LSTM: hidden=16, L=50, lr=0.001, direct head
- TCN: channels=16, L=20, lr=0.001, direct head, kernel 3

Chronological **70/15/15**. Scenarios: S0_stable, B 2×/4×/8×, C_drift (reported), U1–U9. Fair per-model recovery clocks (5% band, 5 consecutive updates). Pre-registration hash is written **before** any test score.

## How to run

1. Open the notebook in Colab. Runtime → T4 GPU recommended for MAIN (CPU works).
2. Set `MODE` in the first code cell:
   - `QUICK` — service prefixes, 10k rows, 2 epochs. Smoke test only, ~3–8 min on CPU. **Do not quote its verdict.**
   - `PRELIM` — full official CSVs (~1.8 GB), 100k-row stride, ~20–40 min on a T4.
   - `MAIN` — full CSVs, 1M-row chronological stride (the confirmation run), ~45–120 min on a T4; a bit longer on CPU.
   - `FULL` — all usable rows after the merge (tens of millions). Optional; several hours and a lot of RAM.
3. Run all. Nothing to upload. No paid API calls.
4. Download `second_trace_results_<MODE>.zip`.

## Caveats

- Costs are estimated; shocks are synthetic; services are mapped to price tiers, not named models.
- Conversation starts two days after Code, so the first part of the merged week is Code-only.
- QUICK is a prefix smoke test, not a result.
- One new trace family, two services, one test window.

## Other files

- `build_second_trace_nb.py` rebuilds the notebook. It writes only inside this folder.
- `smoke_quick_*` (if present) are a local CPU smoke run. **Not results.**
