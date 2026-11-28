# Real price-history sources and caveats (retrieved 2026-11-28)

## Primary source (used for every row in real_price_history.csv)
- **jvrck/openrouterlist**, MIT licence. A GitHub Action snapshots OpenRouter's public `https://openrouter.ai/api/v1/models` every 12 hours since 2024-09-21 and keeps a change-point ledger.
- Ledger file: https://raw.githubusercontent.com/jvrck/openrouterlist/main/data/history/prices.json  (as_of 2026-11-28, 1,174 models)
- Per-model pages: https://openrouterlist.jvrck.com/m/<openrouter-model-id>/  (also in the CSV, column model_page_url)
- Each CSV row = one observed change point: `date` (UTC date the snapshot saw it) and the input/output price in USD per 1M tokens in force from that date until the next row.

## Coverage
- 300 rows, 21 OpenRouter model ids, 2024-09-21 to 2026-11-27; 277 usable (see excluded_reason: 3 `zero_price` rows (free-tier/promo artefacts) and 20 `superseded_same_day` (a later price on the same day wins)).
- All 6 DARS models are present. Rows per model: llama-3.3-70b 45, mistral-small-3.2 18, deepseek-chat-v3.1 14, gemma-3-12b 10, qwen3-32b 9, **gemini-2.5-flash-lite 1 (never changed)**.
- All 18 xRouteBench models are mapped (`xroutebench_model_names`; `match_quality`). 14 are the same weights under the same name; 4 are proxies: llama-3-8b-instruct-lite (Together INT4 -> OpenRouter llama-3-8b-instruct), qwen2.5-7b-instruct-turbo (-> qwen-2.5-7b-instruct), deepseek-v3.1 (-> deepseek-chat-v3.1), llama-3.3-70b-instruct-turbo (-> llama-3.3-70b-instruct). rnj-1-instruct and cogito-v2.1-671b have a single price point (flat). Several older models stopped being listed (gemma-2-9b-it last seen 2026-04-14, mistral-7b-instruct-v0.3 2026-03-03, mixtral-8x22b ...); their last price is carried forward.
- Gaps: no first-party (provider-page) price history exists in any public dataset I could find for these open-weight models before 2026-08; Wayback/CDX provider-page scraping was NOT done.

## Independent cross-checks done
1. **sambombay/ai-model-price-changes** (HF; separate daily scraper of the same OpenRouter catalogue): 70 input/output change events for our models between 2026-10-08 and 2026-11-23; 56 match the same day exactly and 64 match within +/-1 day (the rest are intraday flips seen by only one of the two scrapers).
2. **uwuclxdy/ai-pricelog** (first-party provider pages, branch `mommy`): Google gemini-2.5-flash-lite $0.10/$0.40 flat 2025-06 -> 2026-08 (agrees with the single OpenRouter row); DeepInfra llama-3.3-70b-turbo flat $0.10/$0.32 on 2026-08-29, 09-30, 10-15; Together llama-3.3-70b $0.88 -> $1.04 (2026-05-29).
3. DARS's own recorded costs, regressed on its token counts, imply prices (in/out $/Mtok): gemma-3-12b 0.04/0.13, mistral-small-3.2 0.075/0.20, llama-3.3-70b 0.14/0.34, gemini-2.5-flash-lite 0.096/0.42, deepseek-v3.1 0.29/0.98, qwen3-32b 0.09/0.37. They sit inside the OpenRouter timeline (roughly Sep-Nov 2025), so the real prices and DARS's costs are consistent.

## Caveats (important)
- **OpenRouter's advertised price is the price of the default routed host.** For open-weight models it moves when OpenRouter re-routes between hosts, so many "changes" are provider switches and flip back within days (llama-3.3-70b: $0.10/$0.32 <-> $0.59/$0.79 <-> $0.71 between 2026-08-26 and 2026-11-27, while DeepInfra's own list price stayed $0.10/$0.32). They are real prices a user paying through OpenRouter defaults would have faced, but they are NOT all list-price changes by one provider. The replay therefore contains real, noisy, reversible shifts. Closed-model first-party pages are much flatter.
- Dates are the snapshot-observed date (12-hourly granularity), not the provider's announcement date. Cached-token and batch prices are not included.
- For xRouteBench the true prices were NVIDIA/Together prices; OpenRouter movement of the same weights is only a proxy. The stream's calendar dates are an assumption (xRouteBench/DARS queries have no timestamps): stream position is mapped linearly onto the window.
- The replay measures drift **since the window's first day**: factor = price in force on the query's day / price on day 1 (token-weighted using each query's real prompt and completion token counts). It assumes the predictors' training costs correspond to day-1 prices.
