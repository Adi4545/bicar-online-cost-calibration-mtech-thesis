# Historical Pricing & Tariff Replay Audit (`omega_inf_v4`, Section 30)

**Role:** Historical Pricing & Dataset Provenance Critic (Div G Roles 31, 32, 35)  
**Audit Date:** `2026-11-27`  
**Inspected Artifacts:**  
- [verified_historical_tariffs.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/config/verified_historical_tariffs.json) (lines 1–418)  
- [historical_pricing_verification_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/historical_pricing_verification_report.md) (lines 1–55)  
- [historical_tariffs_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/historical_tariffs_v3.py) (lines 1–145)  
- [horizon_pacing.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/src/controllers/horizon_pacing.py) (lines 114–222)  
- [sprout_pricing.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/data/metadata/sprout_pricing.json) (lines 1–26)

---

## 1. Four-Layer Epistemic Separation (Section 30 Mandate)

Previous summaries risked conflating real provider pricing announcements with counterfactual routing simulations. Under Section 30, all `A1` pricing claims MUST distinguish four strictly separate layers:

| Layer | Epistemic Status | What It Is in `omega_inf_v3` / `v4` | What It Is **NOT** |
|---|---|---|---|
| **1. Authentic Tariff Schedule** | **Historical Fact** (`SOURCED` via official changelogs/blogs) | `10` verified provider price-change events (2024-04 to 2025-09) and `8` verified static model baselines in `verified_historical_tariffs.json` (plus `4` explicitly excluded `UNVERIFIED` items). | Not a live API billing trace; excludes prompt-caching/batch discounts from primary replay. |
| **2. Recorded Benchmark Tokens** | **Frozen Empirical Log** (`OBSERVED` in Parquets) | Per-prompt `(in_tok_true, out_tok_true)` logged when upstream benchmarks (`SPROUT`, `Frontier`, `R2-Bench`) were originally collected. | Does **not** capture behavioral/CoT-length elasticity or model-version drift when tariffs change in production. |
| **3. Simulated Tariff Replay** | **Counterfactual Simulation** (`historical_tariffs_v3.py`) | Maps authentic `(p_in_t, p_out_t)` rates onto synthetic stream indices (`t0 = T//3`, diurnal `t % 300 in [150, 250)`, `T//5, T//2, 3T//4`) using recorded tokens (`in_k * p_in + out_k * p_out`) plus schema approximations noted in §3 below. | Not real chronological production timestamps; assumes fixed prompt-arrival mixes and synchronous uncached billing. |
| **4. `TariffInformed` Baseline vs. Receipt-Only Router** | **Algorithmic Information Boundary** (`horizon_pacing.py`) | **`TariffInformed`** knows the announced schedule `(p_in_t, p_out_t)` ex-ante at step $t$ and scales ex-ante `in_tok_hat, out_tok_hat`—remaining **100% blind** to realized `out_tok_true` and `C_true`. **Receipt-only routers** (`EWMA-PM`, `BiCaR-Shared`) observe **neither** tariff announcements nor token breakdowns, seeing only post-call scalar `$` `c_t`. | `TariffInformed` is an upper-information *tariff-aware* control, **not** an oracle (it still incurs token-prediction error), whereas `[ORACLE: TrueC-PD]` sees realized post-call `C_true` ex-ante. |

---

## 2. Verification of Authentic Tariff Events (`verified_historical_tariffs.json`)

Direct inspection of `verified_historical_tariffs.json` and cross-checking key OpenAI/DeepSeek/Google entries via `search_web` confirms:
1. **Verified Price Cuts (4 in-place/generational + 1 unified cut):**
   - `OPENAI_GPT4_TO_TURBO_2024_04` (`2024-04-09`): `$30/$60 -> $10/$30` (`-66.7% / -50.0%`).
   - `OPENAI_GPT4O_2024_08_06` (`2024-08-06`): `$5/$15 -> $2.50/$10` (`-50.0% / -33.3%`, cached `$1.25`).
   - `GOOGLE_GEMINI_1_5_FLASH_2024_08_12` (`2024-08-12`): `$0.35/$1.05 -> $0.075/$0.30` (`-78.6% / -71.4%`, `<=128k`).
   - `OPENAI_O3_PRICE_CUT_2025_06_10` (`2025-06-10`): `$10/$40 -> $2/$8` (`-80.0% / -80.0%`, cached `$0.50`) — **independently corroborated via `search_web` in this session**.
   - `DEEPSEEK_V3_2_EXP_CUT_2025_09_29` (`2025-09-29`): `$0.56/$1.68 -> $0.28/$0.42` (`-50.0% / -75.0%`).
2. **Verified Price Hikes & Restructures (3 events):**
   - `DEEPSEEK_V3_PROMO_END_2025_02_08`: `$0.14/$0.28 -> $0.27/$1.10` (`+92.9% / +292.9%` promo expiration).
   - `GOOGLE_GEMINI_2_5_FLASH_GA_2025_06_17`: `$0.15` in / `$0.60` non-thinking / `$3.50` thinking $\to$ `$0.30 / $2.50` unified (`+100%` in, `+316.7%` non-thinking out, `-28.6%` thinking out).
   - `DEEPSEEK_V3_1_UNIFIED_2025_09_05`: ended diurnal off-peak and unified V3/R1 to `$0.56 / $1.68` (`+107.4% / +52.7%` vs. V3 peak; `-23.3%` R1 output).
3. **Verified Diurnal Square-Wave Tariffs (2 events, `16:30–00:30 UTC`):**
   - `DEEPSEEK_V3_OFFPEAK_2025_02_26`: `$0.27/$1.10 -> $0.135/$0.55` (`-50%` daily cycle).
   - `DEEPSEEK_R1_OFFPEAK_2025_02_26`: `$0.55/$2.19 -> $0.135/$0.55` (`-75%` daily cycle).
4. **Verified Static Baselines & Honest Exclusions:** `o3-mini` (`$1.10/$4.40`, corroborated via `search_web` and matching `sprout_pricing.json`), `gpt-4o-mini` (`$0.15/$0.60`), `gpt-5` (`$1.25/$10`), `claude-3-5-sonnet` / `claude-sonnet-4` (`$3/$15`), `gemini-2.5-pro` (`$1.25/$10` `<=200k`), `llama-3.1-70b/405b` provider dispersion. `llama-3.1-405b` AWS Bedrock adjustments remain properly excluded as `UNVERIFIED`.

---

## 3. Code-Level Audit of Schema Approximations & Replay Caveats

Line-by-line inspection of [historical_tariffs_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/historical_tariffs_v3.py) and [horizon_pacing.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/src/controllers/horizon_pacing.py#L114-L222) reveals **5 exact schema approximations** that MUST be disclosed alongside every `A1` result:

1. **`SPROUT_Hist_Jun2025_o3_Cut80` Applies `o3`'s `-80%` Ratio to `o3-mini` (`_ratio` Approximation):**
   - **Code (`historical_tariffs_v3.py:60-69`, `horizon_pacing.py:142-148`):** Multiplies `openai-o3-mini` costs by `0.5 * (2.0/10.0 + 8.0/40.0) = 0.20` (`$1.10/$4.40 -> $0.22/$0.88`).
   - **Audit Finding:** OpenAI's June 10, 2025 `-80%` price cut applied to **`o3`** (`$10/$40 -> $2/$8`), whereas `o3-mini` itself remained static at `$1.10/$4.40` in `verified_static_baselines`. Because `SPROUT-o3mini` includes `o3-mini` rather than `o3`, this scenario simulates a *proportional reasoning-tier transfer* (explicitly tagged `OPENAI_O3_PRICE_CUT_2025_06_10_ratio`) rather than an actual `o3-mini` invoice cut.
2. **`Frontier_Hist_Gemini25Flash_Jun2025_GA` Non-Thinking Pre-GA Proxy:**
   - **Code (`historical_tariffs_v3.py:102-111`, `horizon_pacing.py:174-181`):** Uses `output_non_thinking = $0.60/1M` pre-GA (`-> $2.50/1M` GA, a `+316.7%` output hike).
   - **Audit Finding:** `LLMRouterBench-Frontier` logs aggregate `out_tok` without separating thinking vs. non-thinking tokens. If `gemini-2.5-flash` ran in thinking mode pre-GA (`$3.50/1M`), the GA unification to `$2.50/1M` was actually a `-28.6%` output *cut*, not a `+316.7%` hike.
3. **`MultiProvider_Hist_Combined` on `R2-Bench` Applies `Gemini 2.5 Flash` GA Rates to `gemini-flash` (`$0.10/$0.40` Baseline):**
   - **Code (`historical_tariffs_v3.py:134`, `horizon_pacing.py:205`):** `_find_model_indices(models, "gemini-2.5-flash") + _find_model_indices(models, "gemini-flash")` matches `R2-Bench`'s `gemini-flash` (whose OLS-verified baseline tariff in `R2-Bench` is `$0.10/$0.40`, i.e., Gemini 2.0 Flash) and overwrites it with `Gemini 2.5 Flash` Preview $\to$ GA rates (`$0.15/$0.60 -> $0.30/$2.50`).
   - **Audit Finding:** Previously undocumented in [historical_pricing_verification_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/historical_pricing_verification_report.md)! In `V3-EV1` `A1_R2_Hist_MultiProvider`, `gemini-flash` undergoes a synthetic model-tier upgrade (`$0.10/$0.40 -> $0.15/$0.60 -> $0.30/$2.50`) alongside `gpt-4o` (`$2.50/$10.00`, which actually matches `R2-Bench`'s existing `gpt-4o` OLS rate, so `gpt-4o` has a zero step there).
4. **`Frontier_Hist_DeepSeek_Sep2025_UnifiedCut` Applies `V3.1` Unified Baseline to Both `deepseek-v3` and `deepseek-r1`:**
   - **Code (`historical_tariffs_v3.py:113-122`, `horizon_pacing.py:183-190`):** `_find_model_indices(models, "deepseek")` re-prices both `deepseek-v3-0324` and `deepseek-r1-0528` to `$0.56/$1.68` pre-cut and `$0.28/$0.42` post-cut. This faithfully reflects the unified `V3.1 -> V3.2-Exp` pricing regime, though the benchmark completions came from earlier snapshots (`0324`/`0528`).
5. **Diurnal Cycle Discretization & Synchronous Uncached Assumption:**
   - `Frontier_Hist_DeepSeek_Diurnal_OffPeak` discretizes the `8h / 24h` UTC off-peak window (`16:30–00:30 UTC`) as `100` off-peak queries per `300`-query cycle (`(t % 300) in [150, 250)`), assuming uniform arrival rate across 24 hours and uncached synchronous API calls (ignoring `cached_input` and `batch` discounts).

---

## 4. Audit Verdict for `omega_inf_v4`

1. `verified_historical_tariffs.json` is **authentic and source-verified** (zero fabricated rates).
2. All `A1` results in `v4` must be described explicitly as **counterfactual historical tariff replays over recorded benchmark tokens**, **not** live production API traces.
3. The 5 schema approximations above (especially `o3` ratio on `o3-mini`, `Gemini 2.5 Flash` non-thinking pre-GA assumption, and `R2-Bench` `gemini-flash` mapping in `MultiProvider_Hist_Combined`) must be explicitly footnoted in `v4` tables and `TariffInformed` comparisons.
