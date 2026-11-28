# Novelty check, full text (2026-11-28, IST). Public web only. No repo data used. No paid calls.
Method: pdftotext on arXiv/ACL PDFs, then grep + reading the relevant sections. Text files are saved beside this file.
"Full" = main text read for price drift, cost estimation, ablation and overspend. Appendices were skimmed by search, not read line by line.

| Paper | Calibrates cost online? | Tests price drift / cost misspec? | Isolates calibration (ablation)? | Tail / worst-case overspend? | Venue / status | Read |
|---|---|---|---|---|---|---|
| ParetoBandit 2604.00136 | PARTLY. Pacer uses EMA of realised cost; arm cost = list price (static); no learned per-model correction | YES. Gemini price cut to $0.10/M then restored; 20 seeds (Sec 4.3, Table 2) | PARTLY. Pacer on/off, forgetting on/off, "Recalibrated bandit (oracle price knowledge)". Not a calibrator-inside-pacer isolation | Cost/ceiling ratios with CIs (e.g. 5.50x no-pacer vs 1.04x pacer, tight Phase 3; 6.9x in quality-drop test). Means, not quantiles | arXiv only (v2 14 Apr 2026, independent author). OpenReview: NOT FOUND | Full text |
| DR-Sparse 2609.00662 | YES. Rolling estimates of reward and resource use | Drift YES (model updates, mix shift), synthetic. Price change only mentioned in protocol text | NO for cost calibration. Window / frozen-router comparison | Hard meter, "no violation". No tail stats | arXiv only (1 Sep 2026). OpenReview: NOT FOUND | Full text |
| ADP-HT 2611.05835 | YES. Learns response-length tail, so conservative cost bound; token prices known | NO price drift | Component ablation (retry gate, pacing). Cost-head ablation EC.3 listed, NOT read in detail | Tail cost is the core topic. Budget-exhaustion metric, not overspend ratio | arXiv only (4 Nov 2026). OpenReview: NOT FOUND | Full text (main), EC.3 NOT VERIFIED |
| WISERouter 2607.23765 | YES (WR-Online estimates reward and cost) | NO price drift. "Budget drift" only | Adaptive vs static LP: static overshoots budget >5% | No tail stats | arXiv only (26 Jul 2026). OpenReview: NOT FOUND (search hits were other papers) | Full text |
| CoordRoute 2611.34161 | Predicts cost/benefit; fixed price per FLOP | NO price drift. Tests misestimated LOAD (Table 9) | Fixed-price vs coordinated solver ablation | Completion rate, not overspend | arXiv cs.DC only (25 Nov 2026). OpenReview: NOT FOUND | Full text |
| EquiRouter 2602.03478 | NO | NO. "Prices change" is future work (App. F) | NO | NO | NeurIPS 2026 poster (OpenReview v2DOrFK8Wp; arXiv v2 comment "Accepted to NeurIPS 2026") | Full text |
| EA-RAM 2608.12719 | Providers self-report noisy costs | Noise in reported cost/acceptance, no budget pacing, no price drift | NO | NO | OpenReview 0bqBZnxq2T tagged "ICLR 2027 Conference Submission". No decision or public reviews found, so under review / NOT VERIFIED | Full text |
| FLARE (ACL 2026 long, aclanthology 2026.acl-long.1018) | Length-model cost estimate, fixed prices | NO price drift; accuracy OOD test only | NO | NO | ACL 2026 main (Anthology + OpenReview listing "ACL (1) 2026") | Full text |
| BARouter (WWW '26, doi 10.1145/3774904.3792725) | NOT VERIFIED (abstract: "estimated ... query costs") | NOT VERIFIED (abstract: robust to shifting query distributions) | NOT VERIFIED | NOT VERIFIED | Published in WWW 2026 proceedings (ACM page). No arXiv or OpenReview found | ABSTRACT ONLY. ACM PDF blocked by Cloudflare |

## Closest paper: ParetoBandit (arXiv 2604.00136)
Already covers: primal-dual budget pacer, simulated mid-stream price change and restore, a no-pacer ablation, overspend as a multiple of budget (no-pacer 5.50x vs pacer 1.04x), and an "oracle price knowledge" variant. It also says it is the first router "systematically" evaluated under price changes.
Does NOT cover: a calibrator swapped inside the same pacer, a stable-price equivalence test, domain shift, predictor strength, or the matched-spend check.
CAUTION: ParetoBandit's Table 2 has a "5.50x" cell (no-pacer, tight, Phase 3). Your thesis headline is also 5.5x. NOT VERIFIED that this is a coincidence; check in your own logs that yours comes from your run, and cite ParetoBandit.

## Other 2025-26 search
Found only DR-Sparse 2609.00662 (rolling resource estimation under drift, synthetic). Search is not exhaustive. Semantic Scholar was rate-limited. OpenReview search via public API is title-based and partial.

## Verdict: THIN
Method novelty: none. Measurement novelty: thin but real. Price-drift tests with a pacer ablation already exist (ParetoBandit). What I did not find anywhere: (a) cost calibration isolated as the single changed part, (b) equivalence test under stable prices, (c) the finding that the overrun-RATE gain disappears at matched spend. That absence is not proof; BARouter full text is unread.

# Follow-up (2026-11-28 later, IST). Public web only. No repo data, no paid calls.

## BARouter retry — still no full text
Tried: ACM PDF (Cloudflare 403), Semantic Scholar / OpenAlex / Unpaywall (OpenAlex W7152672525: "hybrid" OA pointing only at the ACM DOI; `any_repository_has_fulltext: false`; Unpaywall rejected a placeholder email), arXiv API (no hit), DBLP (bot wall), advisor homepage https://liuxincell.github.io/ (BARouter listed under WWW 2026; news item "LLM Routing accepted at WWW 2026" has an empty href; no PDF link), ORCID of Lingkai Zu (DOI only), GitHub https://github.com/pxyWaterMoon/BARouter (code + experiments, README is essentially empty, no paper PDF).
Status: published WWW 2026 (ACM 10.1145/3774904.3792725). Full text still ABSTRACT + CODE only.

From public code (not the paper; treat as NOT VERIFIED for claims):
- Routes with a cost predictor `cmodel` and a virtual-queue pacer: weight ≈ reward − (Q/V)·cost, then Q ← max(Q + cost − b, 0). This is a primal-dual / BwK-style pacer with online cost prediction.
- Experiment names: various budgets, eta/k sensitivity, "timevarious" on RouterBench. The time-varying notebook compares rewards/budgets over seeds; I did not find the words price, drift, overspend, or miscalibration in the sampled notebooks (`intro`, `exp1`, `exp3`) or `table_env_main.py`. Abstract already says "shifting query distributions."
- Cannot confirm: price-drift tests, calibrator-inside-fixed-pacer ablation, worst-case overspend ratios, spend-matched overrun rates, or a stable-price quality test.

## New papers / artifacts read in full (or as noted)

| Item | Calibrates cost online? | Price drift / misspec? | Isolates calibration? | Tail / worst-case overspend? | Status | Read |
|---|---|---|---|---|---|---|
| Static Before Smart (Subramanian & Karthik; WoAIS '26 / Middleware workshop, 14 Dec 2026) | No | Static repricing sensitivity only (scale T2 prices; best static policy can change). Not mid-stream drift | No | No. Stress-tests aggregate vs exact cost (median 4.81% gap; one AIME slice 52.80%) | Accepted workshop. PDF: https://nithilankarthik.com/papers/static-before-smart.pdf ; program: https://www.serverlesscomputing.org/woais2/program.html | Full extracted text (PDF xref was slightly damaged; body readable) |
| Price Reversal, arXiv 2603.23971 | No (shows predictors are hard) | Listed vs actual cost; cheaper-listed models cost more in 21.8% of pairs, up to 28×. Not a router budget test | No | Reports cost tails (Q99); not budget overspend | arXiv (26 Mar 2026?). OpenReview: not checked this pass | Full |
| You Cannot Pick a Provider From the Price List, arXiv 2609.37902 | Live measurement of provider cost/quality | Provider prices and feasibility drift over time; list prices can look sticky while routing state changes | No | No budget-overspend tails | arXiv 1 Sep? 2026. Blog: https://soilandsilicon.dev/posts/you-cant-pick-an-llm-provider-from-the-price-list/ | Full |
| QoS-Aware Brokering / SLA-Constrained Routing with Drift Detection (Tibermacine; ICWS 2026) | EWMA of observed cost/latency/quality (Ĉ, L̂, Q̂) | Drift test is a silent QUALITY drop at t=500 (CUSUM), not a price change | No | SLA violation rates, not worst-case budget multiples | IEEE ICWS 2026, doi 10.1109/icws72778.2026.00112. Author PDF: https://ctiber.github.io/papers/2026/OT_CT_ICWS_2026.pdf | Full |
| RouteWise (Tian et al.; EuroSys 2027? author PDF) | Effective cost across heterogeneous provider pricing; "self-calibrates" a per-request cost budget B_α(t) | Latency varies over time; pricing schemes differ, not a mid-stream list-price cut | No | SLO violation % , not overspend tails | Author PDF https://realtmxi.github.io/files/2027-eurosys-routewise.pdf. Venue/acceptance NOT VERIFIED beyond the filename | Full |
| Dynamic LLM Routers are Often Misguided, arXiv 2610.02762 | No | No | No | No | arXiv. Commercial routers vs random at matched cost | Abstract + intro via arXiv HTML (not a full local PDF this pass) |
| pi-smart-router #164 / v0.20.0 | YES: rolling actual/estimate ratio per model/tier, soft-biases next-turn cost estimates | Related #165 is peak/off-peak schedule pricing; not a published experiment | Engineering, no research ablation | No | Open-source, closed issue 2 Sep 2026: https://github.com/beettlle/pi-smart-router/issues/164 | Issue + release notes, not a paper |

## Overlap with the three claimed points

(1) Isolate cost calibration inside a fixed pacer, and show no detectable quality change under stable prices.
- STILL NOT FOUND in any full text. Closest method pieces: ParetoBandit (pacer + price-drift, but list prices; no calibrator swap); BARouter code has both a cost predictor and a pacer, but no evidence they isolated the calibrator or ran a stable-price equivalence test; pi-smart-router implements online cost calibration in production code, no such experiment.

(2) Real benefit is cutting worst-case overspend under price changes, not lowering the average overrun rate.
- Still only ParetoBandit is close (cost/ceiling multiples under a price cut/restore; no-pacer 5.50× vs pacer 1.04×). That ablates the PACER, not the CALIBRATOR, and reports means not "overrun rate vs worst-case" as two separate claims.
- Price Reversal and ADP-HT (previous pass) discuss cost tails, but not budget overspend under a price change.
- SLA paper: quality drift, not price; SLA violations, not overspend multiples.

(3) The overrun-rate reduction disappears once spend is matched.
- The specific finding (calibrator vs no-calibrator, overrun rate, matched spend, under price change) is STILL NOT FOUND.
- The METHOD is no longer unique. Static Before Smart is an evaluation contract: compare a router to the best static policy at the same realized dollar budget; they show a RouteLLM GSM8K "routing edge" shrinks from 0.756 to 0.566 pp under dollar matching, and none of nine interior points is individually significant. Held-out lexical routers tie the cost-matched static policy (88.89% at $0.000153/query). Dynamic Routers are Often Misguided: no commercial router beats a random two-model mix at matched cost.
- These papers use spend-matching to test whether ROUTING beats a static/random mix, not whether a COST CALIBRATOR's overrun-rate gain is an artifact of spending less.

## Verdict
Unchanged: THIN but real.
Slightly thinner on point (3), because spend-matched evaluation is now a published workshop method, and others already use "matched cost" to show apparent gains vanish. The remaining slice I still did not find: calibration as the only changed part inside a fixed pacer, plus (a) stable-price quality equivalence and (b) worst-case overspend vs overrun-rate under price changes, with the latter disappearing at matched spend.
BARouter full text remains the main unread risk.
