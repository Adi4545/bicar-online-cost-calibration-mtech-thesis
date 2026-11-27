# Historical Provider API Pricing Verification Report (`A1`)

**Date:** `2026-11-26`  
**Author Role:** Subagent W1-5 — Literature, Novelty & Verified Pricing Scientist  
**Machine-Readable Output:** [verified_historical_tariffs.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/config/verified_historical_tariffs.json)  
**Strict Verification Policy:** Every price, effective date, and source URL below was verified via `search_web`. Unverified price transitions (e.g., ambiguous third-party Llama 3.1 405B Bedrock adjustments) are explicitly labeled **`UNVERIFIED`** and **excluded** from `verified_historical_tariffs.json`.

---

## 1. Executive Summary & Benchmark Stress-Test Implications

- **Models Audited:** 15 models across `SPROUT`, `Frontier`, and `AutoBench`/`RouterBench` (`gpt-4`, `gpt-4o`, `gpt-4o-mini`, `o3-mini`, `o3`, `gpt-5`, `claude-3-5-sonnet`, `claude-sonnet-4`, `gemini-1.5-flash`, `gemini-2.5-flash`, `gemini-2.5-pro`, `deepseek-v3`, `deepseek-r1`, `llama-3.1-70b`, `llama-3.1-405b`).
- **Verified Genuine Price-Change Events:** **10** historical tariff transitions spanning **both sharp price cuts (up to `-80%`)** and **sharp price hikes (up to `+293%` / `+317%`)**, plus **diurnal off-peak cycles (`50%`–`75%` swings)**:
  1. **Asymmetric In-Place Cuts (`-50%/-33%`, `-79%/-71%`, `-80%/-80%`):** `gpt-4o` (Aug 2024), `gemini-1.5-flash` (Aug 2024), `o3` (Jun 2025), `DeepSeek-V3.2-Exp` (Sep 29, 2025). These break passive calibrators when an unvisited arm drops by 3×–5×!
  2. **Real-World Price Hikes (`+93%/+293%`, `+100%/+317%`, `+107%/+53%`):** DeepSeek-V3 promo end (Feb 8, 2025), Gemini 2.5 Flash Preview → GA restructure (Jun 17, 2025), and DeepSeek-V3.1 unified tariff + end of off-peak (Sep 5, 2025). Crucially, real API tariffs *do* experience **2×–4× upward shocks**, validating `omega_inf`'s hike-shock stress tests!
  3. **Diurnal Square-Wave Tariffs (`16:30–00:30 UTC`):** DeepSeek V3 (`-50%`) and R1 (`-75%`) from Feb 26, 2025 to Sep 5, 2025 created deterministic daily 2×–4× step reversals—an empirical reality rarely modeled by stationary bandits or one-shot CUSUM resets.

---

## 2. Verified Historical Price-Change Events (10 Transitions)

| Event ID | Model(s) | Date | Old Tariff (`$/1M` In / Out) | New Tariff (`$/1M` In / Out) | Shift Magnitude | Verified Source |
|---|---|---|---|---|---|---|
| `OPENAI_GPT4_TO_TURBO_2024_04` | `gpt-4` → `gpt-4-turbo-2024-04-09` | `2024-04-09` | `$30.00 / $60.00` | `$10.00 / $30.00` | `-66.7% / -50.0%` | [OpenAI Models / Changelog](https://platform.openai.com/docs/changelog) |
| `OPENAI_GPT4O_2024_08_06` | `gpt-4o` (`05-13` → `08-06`) | `2024-08-06` | `$5.00 / $15.00` | `$2.50 / $10.00` *(cached `$1.25`)* | `-50.0% / -33.3%` | [OpenAI Structured Outputs](https://openai.com/index/introducing-structured-outputs/) |
| `GOOGLE_GEMINI_1_5_FLASH_2024_08_12` | `gemini-1.5-flash` (`≤128k`) | `2024-08-12` | `$0.35 / $1.05` | `$0.075 / $0.30` | `-78.6% / -71.4%` | [Google Developers Blog](https://developers.googleblog.com/en/gemini-15-flash-price-drop-tuning-rollout-complete-and-more/) |
| `DEEPSEEK_V3_PROMO_END_2025_02_08` | `deepseek-chat` (`V3`) | `2025-02-08` | `$0.14 / $0.28` | `$0.27 / $1.10` | **`+92.9% / +292.9%` (Hike)** | [DeepSeek Pricing Docs](https://api-docs.deepseek.com/quick_start/pricing) |
| `DEEPSEEK_V3_OFFPEAK_2025_02_26` | `deepseek-chat` (`V3`) | `2025-02-26` | `$0.27 / $1.10` | `$0.135 / $0.55` *(off-peak)* | `-50.0% / -50.0%` diurnal | [DeepSeek News / Pricing](https://api-docs.deepseek.com/news/) |
| `DEEPSEEK_R1_OFFPEAK_2025_02_26` | `deepseek-reasoner` (`R1`) | `2025-02-26` | `$0.55 / $2.19` | `$0.135 / $0.55` *(off-peak)* | `-75.5% / -74.9%` diurnal | [DeepSeek News / Pricing](https://api-docs.deepseek.com/news/) |
| `OPENAI_O3_PRICE_CUT_2025_06_10` | `o3` | `2025-06-10` | `$10.00 / $40.00` | `$2.00 / $8.00` *(cached `$0.50`)* | `-80.0% / -80.0%` | [OpenAI Changelog](https://platform.openai.com/docs/changelog) |
| `GOOGLE_GEMINI_2_5_FLASH_GA_2025_06_17` | `gemini-2.5-flash` (`Preview` → `GA`) | `2025-06-17` | `$0.15` in / `$0.60` (non-think) / `$3.50` (think) | `$0.30 / $2.50` *(unified)* | **`+100%` in / `+317%` non-think / `-29%` think** | [Google Gemini 2.5 GA Blog](https://developers.googleblog.com/en/gemini-2-5-updates-to-our-family-of-thinking-models/) |
| `DEEPSEEK_V3_1_UNIFIED_2025_09_05` | `DeepSeek-V3.1` (`V3/R1`) | `2025-09-05` | V3 `$0.27/$1.10`; R1 `$0.55/$2.19` | `$0.56 / $1.68` *(hit `$0.07`)* | **V3 `+107%/+53%` hike**; R1 out `-23%`; off-peak ended | [DeepSeek News / Pricing](https://api-docs.deepseek.com/news/) |
| `DEEPSEEK_V3_2_EXP_CUT_2025_09_29` | `DeepSeek-V3.2-Exp` | `2025-09-29` | `$0.56 / $1.68` | `$0.28 / $0.42` *(hit `$0.028`)* | `-50.0% / -75.0%` | [DeepSeek Pricing Docs](https://api-docs.deepseek.com/quick_start/pricing) |

---

## 3. Verified Baseline Tariffs (Static Standard Rates)

- **`gpt-4o-mini`** (`2024-07-18`): `$0.15` input / `$0.60` output per 1M ([OpenAI](https://openai.com/index/gpt-4o-mini-advancing-cost-efficient-intelligence/)).
- **`o3-mini`** (`2025-01-31`): `$1.10` input / `$4.40` output per 1M ([OpenAI](https://openai.com/index/openai-o3-mini/)).
- **`gpt-5`** (`2025-08-07`): `$1.25` input / `$10.00` output per 1M (`$0.125` cached input) ([OpenAI](https://openai.com/index/gpt-5/)).
- **`claude-3-5-sonnet`** (`2024-06-20`): `$3.00` input / `$15.00` output per 1M (`$1.50/$7.50` Batch API, `$0.30` cache read) ([Anthropic](https://www.anthropic.com/news/claude-3-5-sonnet)).
- **`claude-sonnet-4`** (`2025-05-22`): `$3.00` input / `$15.00` output per 1M (`$1.50/$7.50` Batch API, `$0.30` cache read) ([Anthropic](https://www.anthropic.com/news/claude-4)).
- **`gemini-2.5-pro`** (`2025-06-17` GA): `$1.25` input / `$10.00` output per 1M (`≤200k` tokens); `$2.50` input / `$15.00` output (`>200k` tokens) ([Google](https://developers.googleblog.com/en/gemini-2-5-updates-to-our-family-of-thinking-models/)).
- **`llama-3.1-70b`** (`2024-07-23`): AWS Bedrock `$0.72 / $0.72`; Together AI `$0.88 / $0.88`.
- **`llama-3.1-405b`** (`2024-07-23`): Together AI `$3.50 / $3.50`; Fireworks AI `$3.00 / $3.00`.

---

## 4. `UNVERIFIED` / Excluded Items & Verification Caveats

1. **`llama-3.1-405b` AWS Bedrock In-Place Price-Cut Claim — `UNVERIFIED` (Excluded):** Third-party aggregator summaries reported Bedrock rates between `$2.13` and `$2.50` per 1M tokens without an authoritative AWS pricing changelog or effective transition date. Excluded from `verified_historical_tariffs.json`.
2. **`llama-3.1-70b` / `405b` Together/Fireworks Price Cuts — `UNVERIFIED` (Excluded):** Minor variations across turbo/flex endpoints (`$0.88`–`$1.04` for 70B; `$3.00`–`$3.50` for 405B) represent provider/tier dispersion rather than verified single-endpoint historical price-change events.
3. **DeepSeek 2026 V4 Architecture (`deepseek-flash` / `v4-pro`):** Mentioned in later 2026 docs after legacy `deepseek-chat`/`deepseek-reasoner` retirement, but excluded because `Frontier` benchmark models are `deepseek-v3` and `deepseek-r1`.
4. **Prompt Caching / Batch Multipliers:** Verified for OpenAI, Anthropic, Google, and DeepSeek, and recorded as auxiliary fields; standard synchronous uncached API rates should remain the primary benchmark tariff baseline unless a caching workload is explicitly modeled.
