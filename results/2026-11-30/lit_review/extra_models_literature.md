# Has anyone already compared these extra models for online LLM cost/price calibration?

**Question.** For the M.Tech thesis *Online Cost Calibration for Budget-Constrained Multi-LLM Routing*: has anyone already published a comparison of the following methods, used as *online cost calibrators* (correcting a router’s predicted per-request cost by a learned or online ratio, under API price changes, drift, or shocks), against EWMA / adaptive EWMA / LSTM?

The methods asked about are:

1. Change-point detection (CUSUM, Page–Hinkley, or Bayesian online change-point) **plus an EWMA reset** after a detected jump.
2. A Kalman-filter calibrator.
3. Holt’s linear (trend) smoothing.
4. A sliding-window median.
5. A temporal convolutional network (TCN) or a small time-series Transformer.
6. LightGBM / other gradient-boosted trees on **lagged cost ratios**.

**Our findings (for context, not claimed as prior work).** On BurstGPT with estimated token×list-price costs, a plain LSTM beat simple smoothers while prices were stable and failed after large synthetic price jumps. Adaptive EWMA and moving averages recovered faster. A later hybrid of LSTM + AdaptiveEWMA was better in some settings but was picked after seeing the test and still lost on some large or unusual jumps.

**How this note was made.** Web, arXiv, Semantic Scholar, ACL Anthology, and Google-Scholar-style searches were run on 30 November 2026 (Asia/Calcutta). This note starts from the earlier LSTM-vs-EWMA review in `lstm_vs_ewma_literature.md` and looks only for the six methods above. Every paper cited for a finding was opened at least as far as its abstract page; several were read in HTML or PDF beyond the abstract. Software READMEs are labelled as software, not papers. A missing paper is not proof that the paper does not exist; it only means it was not found and verified in this search.

**BARouter still unread in full.** See the end of this note. That remains the main unread risk for the broader “no one has done online cost calibration in a budgeted router” claim. Nothing found in the official abstract, author homepage, Unpaywall, or OpenAlex suggests that BARouter ran this particular bake-off, but that is not a full-text check.

---

## Short answer

**I did not find a paper that ran this exact comparison.** No opened paper takes these six methods (or a subset of them) as *receipt-ratio / unit-price calibrators*, tests them against EWMA, adaptive EWMA, and LSTM, and reports results under stable prices and under price shocks, in or out of a budgeted multi-LLM router.

What I did find is weaker, and should be described accurately:

- In **LLM routing**, some of the *ingredients* already appear, but they are used for a different job (track QoS, predict output *length* from the query, or pace a budget). The closest ingredients are EWMA + CUSUM in an LLM broker, and tree models (random forest, XGBoost) that predict length and then multiply by a **known** unit price.
- In **software** (not papers), at least one LLM-spend library already uses Holt / Holt–Winters and Page–Hinkley, and can flag a shift in effective price. That is aggregate spend forecasting, not a router calibrator bake-off.
- In **ordinary forecasting**, the idea “detect a jump, then restart or refit a smoother” is old. That is useful background, not an LLM-routing result.

The honest way to position a new change-point + EWMA experiment is therefore **not** “we invented change-point smoothing,” and **not** “nobody has ever put CUSUM next to EWMA in an LLM router.” It is: *we did not find a test of change-point detection used to reset a cost-ratio EWMA after a list-price jump, compared with adaptive EWMA and LSTM, on the receipt-calibration problem this thesis studies.*

---

## Per-method verdict

| Method | In LLM routing *cost-ratio / price* calibration vs EWMA / adaptive EWMA / LSTM? | Closest verified thing |
| --- | --- | --- |
| (1) CUSUM / Page–Hinkley / BOCPD + **EWMA reset** | **No exact match. Partial** use of EWMA + CUSUM in an LLM router, but not this job. | Tibermacine & Tibermacine, ICWS 2026: EWMA tracks quality, latency, and cost; two-sided CUSUM isolates *quality* (semantic API) drift. CUSUM does not reset the cost EWMA after a list-price jump. Experiment is quality degradation, not a price multiplier. |
| (2) Kalman filter calibrator | **No** opened LLM routing or LLM cost-calibration paper uses a Kalman cost calibrator. | Only the general fact, from forecasting, that exponential smoothing has a state-space form (Hyndman et al. 2002, author page opened). |
| (3) Holt linear (trend) smoothing | **No** opened academic paper. **Software only.** | `tokenforecast` (opened README): can auto-select Holt, Holt–Winters, or simple ES to forecast *aggregate* LLM spend. Not a published bake-off, and not a per-request router calibrator. |
| (4) Sliding-window median | **No** opened paper uses a sliding-window median as a cost-ratio calibrator. | Some routers use a *static* median output length as a pricing baseline (Scout; also discussed as a mean-length proxy in FLARE). That is a per-query length baseline, not an online median of recent cost ratios. |
| (5) TCN or small time-series Transformer | **No** opened paper uses a TCN or a time-series Transformer to calibrate a cost ratio under price drift. | FLARE (ACL 2026) compares XGBoost with a **BERT + MLP** length predictor (query text/features, not a lagged-ratio series). S³ and related serving papers use BERT-style length models for batching, not dollar-price shocks. |
| (6) LightGBM / GBDT on **lagged ratios** | **No** opened paper trains GBDT on lagged cost ratios or tests it under unit-price shocks against EWMA / LSTM. **Partial:** tree models already predict *length* (hence cost at a known price). | MixLLM (NAACL 2025): random forest, MLP, or k-NN predict length; cost = length × published unit price. FLARE (ACL 2026): lightweight **XGBoost** length/accuracy predictors, compared with BERT. Neither paper is a ratio-calibrator bake-off. |

---

## (a) Exact match in LLM routing cost calibration

**None found.** I did not open any paper that:

- calibrates a predicted bill by an online ratio (or log-ratio) after receipts arrive,
- includes change-point + EWMA reset, Kalman, Holt, a sliding-window median, a TCN / time-series Transformer, or GBDT on lagged ratios,
- compares those methods with EWMA / adaptive EWMA / LSTM,
- and tests the comparison under API list-price changes or synthetic price shocks.

This is a search conclusion, not a proof of absence.

---

## (b) Partial matches: one of the methods used in LLM routing or cost prediction

These papers are real, and they are the ones a reader might think already “did the comparison.” They did not, for the reasons given.

### Closest for method (1): EWMA + CUSUM in an LLM router, but not a price-calibrator reset

**QoS-Aware Brokering for LLM-as-a-Service: SLA-Constrained Routing with Drift Detection.** Okba Tibermacine, Chouki Tibermacine. IEEE ICWS 2026. Author PDF opened: https://ctiber.github.io/papers/2026/OT_CT_ICWS_2026.pdf

This is the closest verified LLM-routing paper to “change-point + EWMA.” After each call, the broker updates **EWMA trackers** for quality \(\hat{Q}\), latency \(\hat{L}\), and cost \(\hat{C}\), and prunes models that would break latency or cost SLAs. A separate **two-sided CUSUM**, credited to Page (1954), watches the *quality* score and quarantines a model if the quality distribution shifts; a negative CUSUM can later re-admit it. Cost itself is defined from **provider-specific token rates** times prompt tokens and an expected output length, so unit prices are treated as known. The opened drift experiment is sudden *semantic / quality* API degradation, not a list-price multiplier. The paper argues that EWMA is good for noisy physical metrics (it names latency and rate limits) and *not enough by itself* for noisy quality drift — that is why CUSUM is added. It does not reset the cost EWMA after a price jump, and it does not compare CUSUM+EWMA with adaptive EWMA or an LSTM cost model.

So: the *pair of tools* (EWMA and CUSUM) already appears in an LLM router. The *job* (reset a cost-ratio smoother when the unit price jumps, and bake it off against LSTM) does not.

### Closest for methods (5)–(6): tree models and a BERT baseline that predict length, then apply a known price

**MixLLM: Dynamic Routing in Mixed Large Language Models.** Xinyuan Wang, Yanchi Liu, Wei Cheng, Xujiang Zhao, Zhengzhang Chen, Wenchao Yu, Yanjie Fu, Haifeng Chen. NAACL 2025. PDF opened: https://arxiv.org/pdf/2502.18482 and https://aclanthology.org/2025.naacl-long.545/

Per-model regressors predict quality and **response length**; cost is prompt length × published input price plus predicted length × published output price (prices taken from a public source, Artificial Analysis). The opened configurations section says quality uses **random forest** for all LLMs, and length (hence cost) uses a mix of **MLP, random forest, and k-NN**, chosen per LLM. Predictors can be updated with continual training as queries and feedback change. There is no LSTM or EWMA ratio calibrator, and no experiment in which the *unit price itself* jumps. If the published price in the formula is stale, the length model cannot fix the bill.

**FLARE: Fine-Grained Length-Aware Routing for Resource-Efficient Heterogeneous LLM Serving.** Yujia Fu, Heming Zhong, Dan Huang, Yutong Lu. ACL 2026. PDF opened: https://aclanthology.org/2026.acl-long.1018.pdf

A length-aware multi-LLM router. Length and accuracy predictors are **lightweight XGBoost** models on tabular query/model features. The authors compare XGBoost with a **BERT encoder + MLP head** that regresses output length, and prefer XGBoost for their feature design. Latency is a linear function of predicted length; cost is treated as an efficiency metric derived from that length-aware model, not as an online ratio of actual to predicted dollars after a price change. There is no EWMA, Kalman, CUSUM, TCN, or price-shock experiment in the opened text. Online XGBoost updates are mentioned as cheap CPU work, not as a response to list-price drift.

These two papers support a narrower claim already made in the earlier review: *learned per-query length predictors, including tree models, already exist in LLM routing.* They do not support “GBDT on lagged cost ratios was already compared with EWMA and LSTM under price shocks.”

**Scout Before You Route** (Milios & Pal, arXiv:2611.09028, 2026; opened in the earlier review) and **BEST-Route** (Ding et al., arXiv:2506.22716, 2025; earlier review) also price length at known token rates. Scout reports savings against **median-length pricing**. That median is a static baseline for “every query costs the median length,” not a sliding-window median of recent cost ratios. FLARE similarly studies a coarse mean-length proxy when the length predictor is degraded. I did not treat these as method (4).

### Already covered in the earlier review (still not this bake-off)

These remain relevant context, but they do not fill the gap:

- **ParetoBandit** (Taberner-Miller, arXiv:2604.00136, 2026): budget pacer with a cost **EMA** and geometric forgetting; tests a mid-stream price *drop* and restore. No change-point reset, Kalman, Holt, median, TCN, or GBDT-ratio bake-off against LSTM. https://arxiv.org/abs/2604.00136
- **DR-Sparse** (Lee & Wong, arXiv:2609.00662, 2026): rolling-window re-estimation of reward and resource use; not a median calibrator and not a price-shock bake-off. https://arxiv.org/abs/2609.00662
- **Dual-Pool** (Liu et al., arXiv:2604.08075, 2026): EMA of a **bytes-per-token** ratio for GPU-pool dispatch, not a dollar-ratio calibrator across APIs. https://arxiv.org/abs/2604.08075
- **ADP-HT / Pathwise-Budgeted LLM Routing** (Qin, Yu, Zhang, Zhang, arXiv:2611.05835, 2026): conservative cost estimates from coarsened length labels; known prices; length-tail uncertainty, not list-price jumps. https://arxiv.org/abs/2611.05835

I did not find an opened LLM routing paper that uses a Kalman filter, Holt’s linear method, a sliding-window median calibrator, a TCN, or a time-series Transformer for this cost-ratio job.

### Software (not papers): Holt and Page–Hinkley for LLM *spend*, not router calibration

**tokenforecast** (`@takk/tokenforecast`). David Cortes Cavalcante. GitHub README opened: https://github.com/davccavalcante/tokenforecast

A TypeScript library for forecasting *aggregate* LLM spend. The README says the engine is classical exponential smoothing (simple ES, **Holt**, or **Holt–Winters**, chosen by a holdout backtest), plus a Bayesian cold start. Drift detection is **Page–Hinkley**. A separate `detectPriceShifts` flag looks at blended effective price (total cost over total tokens per model); the README warns that this also moves when the input/output mix changes, so a flag is a prompt to investigate, not proof of a provider price change. The FAQ says the forecasting is **not** machine learning and does not claim to be. There is no LSTM comparison, no router, and no per-request cost-ratio experiment.

This is the closest *software* analogue for methods (1) and (3). It should be cited, if at all, as a tool, not as a research comparison.

---

## (c) Analogues in other domains (forecasting under structural breaks)

These papers are **not** about LLM routing. They only show that the proposed ideas are standard in time-series work.

**Change-point detection, then forecast from the new regime.**

- **Bayesian Online Changepoint Detection.** Ryan Prescott Adams, David J. C. MacKay. arXiv:0710.3742, 2007. Abstract and HTML opened: https://arxiv.org/abs/0710.3742  
  The standard online Bayesian method (BOCPD). It tracks the time since the last change and is built for *causal prediction* after abrupt parameter changes. It cites Page’s earlier CUSUM work. It is not about LLM prices, and it is not a bake-off with EWMA or LSTM.

- **Inference about the change-point from cumulative sum tests.** D. V. Hinkley. *Biometrika* 58(3): 509–523, 1971. Abstract page opened: https://doi.org/10.1093/biomet/58.3.509  
  A classic CUSUM / “Page–Hinkley” citation for estimating a change in mean. Abstract only; the PDF is paywalled here.

- **An assessment of practitioners approaches to forecasting in the presence of changepoints.** Jamie-Leigh Chapman, Rebecca Killick. *Quality and Reliability Engineering International* 36(8): 2676–2687, 2020. Accepted manuscript opened: https://eprints.lancs.ac.uk/id/eprint/144747/1/forecasting_changepoints.pdf and https://doi.org/10.1002/qre.2712  
  Compares two practical ways to forecast when there are breaks: put detected changes in as dummy variables, or estimate the change and forecast from the **last segment**. Detection uses PELT. The opened manuscript notes that the same idea can be used with other segment models, and names **exponential smoothing** as one example. The application is software-runtime forecasting, not LLM bills. This is a fair analogue for “detect a break, then restart or refit the smoother.”

Search also surfaced older titles specifically about restarting or adjusting exponential smoothing after a sudden level change (for example McClain, *Journal of Operations Management*, 1981; Jun & Oliver, *Journal of Forecasting*, 1985; Jun, *Journal of Forecasting*, 1989). The publisher pages timed out in this environment, so **those three papers are not treated as verified findings here** and should not be cited from this note until a page is opened.

**Kalman / state-space form of exponential smoothing.**

- **A state space framework for automatic forecasting using exponential smoothing methods.** Rob J. Hyndman, Anne B. Koehler, Ralph D. Snyder, Simone Grose. *International Journal of Forecasting* 18(3): 439–454, 2002. Author publication page opened (PDF link was blocked by a captcha in this environment): https://robjhyndman.com/publications/hksg/ and https://doi.org/10.1016/S0169-2070(01)00110-8  
  The opened page says each exponential-smoothing method in their taxonomy is equivalent to forecasts from a state-space model, which gives likelihoods, prediction intervals, and simulation. This is the standard reason a “Kalman calibrator” is close in spirit to EWMA / Holt, not a new family. It is not an LLM paper, and the full PDF was not obtained here.

**Simple statistical methods versus learned models, including trees.**

Already opened in the earlier LSTM-vs-EWMA review: Makridakis, Spiliotis & Assimakopoulos, *PLOS ONE* 2018 (statistical methods beat popular ML, including neural nets, on M3); Smyl, *International Journal of Forecasting* 2020 (M4 was won by a **hybrid of exponential smoothing and LSTMs**). Those remain the right citations for “a neural net is not automatically safer than a smoother.”

Newly checked for method (6):

- **M5 accuracy competition: Results, findings, and conclusions.** Spyros Makridakis, Evangelos Spiliotis, Vassilios Assimakopoulos. *International Journal of Forecasting* 38(4): 1346–1364, 2022. Journal abstract opened: https://ideas.repec.org/a/eee/intfor/v38y2022i4p1346-1364.html and https://doi.org/10.1016/j.ijforecast.2021.11.013  
  Detailed findings below are taken from the **October 2020 preprint PDF** of the same title and authors, which was opened at https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf. I did not obtain the paywalled 2022 journal PDF. In the opened preprint, most entries used **LightGBM**; first place (YeonJun Im, team YJ STU) was an equal-weighted combination of many LightGBM models; and the authors report that the top methods were “pure” ML methods and substantially better than the statistical benchmarks on this retail dataset. That is evidence that GBDT can win ordinary forecasting competitions. It is **not** evidence that LightGBM on lagged LLM cost ratios will beat EWMA after an unseen price jump (M5 is hierarchical retail sales, not a single abrupt unit-price shock of unknown size).

- **Handling Concept Drift in Global Time Series Forecasting.** Ziyi Liu, Rakshitha Godahewa, Kasun Bandara, Christoph Bergmeir. arXiv:2304.01512, 2023. Already opened in the earlier review: https://arxiv.org/abs/2304.01512  
  Uses **LightGBM** under concept drift, with adaptive weighting of a “recent data” model and an “all data” model. Again, not LLM routing and not a lagged-ratio cost calibrator.

I did not find, and so do not cite, a clean opened bake-off of TCN or a time-series Transformer against EWMA specifically for LLM or cloud *API price* calibration. There is a large literature on TCN / Transformer forecasting in electricity, load, and similar domains; that literature is too far from this question to treat as a substitute comparison.

---

## BARouter (still the main unread full-text risk)

**BARouter: A Budget-adaptive Online Large Language Model Router Framework.** Lingkai Zu, Xiyue Peng, Xin Liu. The Web Conference (WWW) 2026. DOI 10.1145/3774904.3792725.

Opened in this search:

- Official abstract (Lune / ACM-style pages): https://luneresearch.com/papers/9312333a-4b75-473f-b70a-a907d38103d3 and https://dl.acm.org/doi/10.1145/3774904.3792725
- Semantic Scholar record: https://www.semanticscholar.org/paper/BARouter%3A-A-Budget-adaptive-Online-Large-Language-Zu-Peng/e737d6768d92c9a23de61864d662e52546fdb5cc
- Unpaywall and OpenAlex: the work is flagged **open access, CC-BY, hybrid**, published 12 April 2026, but **`url_for_pdf` is null** and **no repository copy** is indexed.
- Author homepage of Xin Liu (ShanghaiTech): https://liuxincell.github.io/ — the paper is listed, but the HTML `href` is empty; the only PDFs linked on that page are an unrelated CV and an older paper. Guessed PDF paths under the site returned 404.
- No arXiv preprint was found. The first author’s public GitHub (`zulk2002`) has no BARouter repository or PDF.
- Direct ACM PDF URLs were blocked by a Cloudflare challenge from this environment.

The official abstract (same text as in the earlier review) says BARouter adjusts the routing policy from estimated response quality, query costs, and real-time budget consumption, adapts to varying initial budgets and evolving input distributions, and has a sublinear-regret guarantee. **Still unverified from the full paper:** how query costs are estimated, whether costs are calibrated online from receipts, whether prices are allowed to change, and whether any of the six methods, or EWMA / LSTM, appear. Until the PDF is read, BARouter remains the main unread risk for literature claims about budgeted online routers. Nothing in the opened abstract is sufficient to say that this bake-off was already done.

---

## One-line novelty verdict for adding change-point + EWMA

**Fair as a simple, pre-registered baseline aimed at your already-measured failure mode (sudden large price jumps); not fair as a claim that you invented change-point smoothing, or that nobody has used CUSUM together with EWMA in an LLM router.** The combination of a jump detector and a smoother is old in forecasting, and ICWS 2026 already uses EWMA (including a cost tracker) plus CUSUM — but CUSUM there watches *quality* and quarantines a model, it does not reset a cost-ratio EWMA after a list-price shock, and it is not compared with adaptive EWMA or LSTM. I did not find that exact test.

---

## Still unverified / open risks

- BARouter (WWW 2026) full text unread, even though Unpaywall marks it CC-BY; no PDF URL was obtained.
- Several 2026 items (ParetoBandit, DR-Sparse, Scout, ADP-HT, and others) may be unreviewed preprints; cite them as such.
- Searches cannot prove a negative. If a later paper, or the BARouter PDF, shows the same bake-off, this claim should be narrowed.
- McClain (1981) and Jun / Jun & Oliver (1985, 1989) look like the most on-point *forecasting* ancestors of “reset / adjust ES after a level change,” but their publisher pages were not successfully opened here.
- Hyndman et al. (2002) is cited from the author’s publication page, not from a full-PDF read.
- M5 journal findings about LightGBM are taken from the October 2020 preprint PDF plus the 2022 journal abstract, not from the paywalled final journal PDF.
- Software libraries are not peer-reviewed comparisons and should not be padded into the related-work count of “papers that already did this.”
