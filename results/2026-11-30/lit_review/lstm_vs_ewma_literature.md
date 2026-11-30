# Has anyone already compared LSTM/GRU with simple online cost calibration for LLM routing?

**Question.** For the M.Tech thesis *Online Cost Calibration for Budget-Constrained Multi-LLM Routing*: has anyone already checked whether a learned sequential model (LSTM, GRU, or similar) beats simple statistical online calibration (EWMA, log-ratio EWMA, adaptive EWMA, moving average) for predicting LLM request cost or price drift, especially inside a budget-constrained multi-LLM router?

**Our findings (for context, not claimed as prior work).** On 1M BurstGPT requests with estimated token×list-price costs, a plain LSTM beat log-ratio EWMA under *stable* prices (much of the gain came from knowing the current prompt length, not from memory of past bills). After synthetic 2×/4×/8× price jumps it failed and did not recover. A shock-trained LSTM beat simple methods *inside* its trained shock range (including some unseen ramps and reverts) but lost on larger out-of-range shocks (16× jump, 0.1× cut) and recovered much more slowly.

**How this note was made.** Web, arXiv, Semantic Scholar, and Google-Scholar-style searches were run on 30 November 2026 (Asia/Calcutta). Every paper below was opened at least as far as its abstract page (many were read in HTML or PDF beyond the abstract). Nothing is cited from a search snippet alone. A missing paper is not proof that the paper does not exist; it only means it was not found and verified in this search.

---

## Short answer

**I did not find a paper that ran this exact comparison.** No opened paper trains an LSTM or GRU to predict a cost-correction factor (or log-ratio) from past bills, then tests it against EWMA / log-ratio EWMA / adaptive EWMA / moving average under stable prices *and* price shocks, in or out of a budgeted multi-LLM router.

That is a search conclusion, not a proof of absence. One important gap remains: **BARouter (WWW 2026) was available only as an official abstract**; the full PDF was not obtained, so its cost-prediction method is unverified.

The closest verified work does related but different things: it either (a) adapts a *budget pacer* or bandit to a price change with forgetting/EMA, without an LSTM-vs-EWMA bake-off; (b) learns a *per-query length/cost predictor* and sometimes updates it online, without testing unit-price shocks; or (c) uses EWMA to track API health or tokenisation ratios, not to calibrate a cost multiplier after a list-price jump.

The honest way to position the result is therefore **not** “we invented a new router,” but: *we tested a natural alternative — a learned sequential calibrator — and found that it helps only while prices stay inside the regime it was trained on; simple online statistics remain safer when the size of a price change is unknown.* That measurement is consistent with the general forecasting literature (simple/hybrid statistical methods are often as good as, or safer than, pure neural models, especially under change), but that literature is about ordinary time series, not LLM bills.

---

## 1. LLM routing under a budget or cost constraint

### 1.1 Offline or static quality–cost routers (no online cost-drift calibration)

These papers set the scene: they route to trade quality against cost. None of the opened texts compares LSTM vs EWMA for *online cost calibration* after prices change.

**RouteLLM: Learning to Route LLMs with Preference Data.** Isaac Ong, Amjad Almahairi, Vincent Wu, Wei-Lin Chiang, Tianhao Wu, Joseph E. Gonzalez, M Waleed Kadous, Ion Stoica. ICLR 2025 (title on the proceedings page: *…from Preference Data*). https://arxiv.org/abs/2406.18665 and https://proceedings.iclr.cc/paper_files/paper/2025/hash/5503a7c69d48a2f86fc00b3dc09de686-Abstract-Conference.html
Learns a router from preference data to choose a strong or weak model and reports large cost cuts at matched quality. Cost is treated as a threshold / call-rate trade-off. It does not predict or calibrate per-request bills online, and it does not study list-price drift.

**FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance.** Lingjiao Chen, Matei Zaharia, James Zou. TMLR 2024 (OpenReview id cSimKw5p6R); earlier arXiv:2305.05176. https://lingjiaochen.com/papers/2024_FrugalGPT_TMLR.pdf
A cascade that learns which model (or sequence of models) to query. It shows large savings against always calling the best model. Prices are taken as known and fixed in the experiments. No online receipt calibrator, and no LSTM-vs-EWMA comparison.

**Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing.** Dujian Ding, Ankur Mallick, Chi Wang, Robert Sim, Subhabrata Mukherjee, Victor Rühle, Laks V.S. Lakshmanan, Ahmed Awadallah. ICLR 2024. https://arxiv.org/abs/2404.14618
A difficulty router between a small and a large model, with a test-time quality knob. Cost is mainly “how often we call the large model,” not a calibrated dollar predictor. No price-drift experiment.

**AutoMix: Automatically Mixing Language Models.** Pranjal Aggarwal, Aman Madaan, Ankit Anand, and co-authors. arXiv:2310.12963 (v5, 2025); also appeared at NeurIPS 2024 (proceedings URL seen in search; the page opened here is the arXiv abstract). https://arxiv.org/abs/2310.12963
Routes from a small model to a larger one using self-verification and a POMDP. Cost is computational / API cost of escalation, not an online bill calibrator.

**RouterBench: A Benchmark for Multi-LLM Routing System.** Qitian Jason Hu, Jacob Bieker, Xiuyu Li, Nan Jiang, Benjamin Keigwin, Gaurav Ranganath, Kurt Keutzer, Shriyash Kaustubh Upadhyay. arXiv:2403.12031, 2024. https://arxiv.org/abs/2403.12031
A routing benchmark and quality–cost evaluation protocol (including AIQ). It records cost outcomes but is not a study of cost-predictor drift or of LSTM vs EWMA calibrators.

**LLMRouter: Unified Infrastructure for Developing, Evaluating, and Deploying LLM Routers** (introduces **xRouteBench**). Tao Feng, Fangxu Yu, Haozhen Zhang, Zhongjie Dai, Liangqi Yuan, Zijie Lei, Weizhi Zhang, Kunlun Zhu, Haodong Yue, Keyang Xuan, Ge Liu, Jiaxuan You. arXiv:2608.06867, 2026. https://arxiv.org/abs/2608.06867
Infrastructure and a multi-scenario benchmark with 18 models and token-derived prices. It compares many routers on quality and inference cost under a shared protocol. It does not, in the opened text, run an online price-shock calibration study or an LSTM-vs-EWMA bake-off.

**BEST-Route: Adaptive LLM Routing with Test-Time Optimal Compute.** Dujian Ding, Ankur Mallick, Shaokun Zhang, Chi Wang, Daniel Madrigal, Mirian Del Carmen Hipolito Garcia, Menglin Xia, Laks V.S. Lakshmanan, Qingyun Wu, Victor Rühle. arXiv:2506.22716, 2025. https://arxiv.org/abs/2506.22716
Chooses a model and a best-of-n sample count. Output length (hence cost) is estimated from *average training-data lengths*. The authors say this estimate has low error for their setting. That is a static average, not an online EWMA/LSTM calibrator, and prices are treated as known.

**Adaptive LLM Routing Under Budget Constraints (PILOT).** Pranoy Panda, Raghav Magazine, Chaitanya Devaguptapu, Sho Takemori, Vishal Sharma. arXiv:2508.21141, 2025. https://arxiv.org/abs/2508.21141
A contextual-bandit router with an online knapsack-style cost policy for user budgets. It adapts to query feedback, not to a changing unit price, and does not compare sequential neural calibrators with EWMA.

**OrcaRouter: A Production-Oriented LLM Router with Hybrid Offline–Online Learning.** Zhenghua Bao, Fengya Tian, Chris Zhang, Zhenjun Chen, Xile Ma, Yi Shi. arXiv:2605.30736, 2026. https://arxiv.org/html/2605.30736v1
A LinUCB router with offline warmup and optional online updates. It is about adapting model choice from rewards, not about calibrating cost forecasts after price changes.

### 1.2 Closest routing papers: drift, budgets, or online cost updates

**ParetoBandit: Budget-Paced Adaptive Routing for Non-Stationary LLM Serving.** Annette Taberner-Miller. arXiv:2604.00136, 2026 (independent technical report; not a confirmed venue). https://arxiv.org/abs/2604.00136
**Closest work on price drift inside a budgeted router.** It argues that prior routers neither enforce a dollar ceiling in closed loop nor adapt online to post-deployment price or quality shifts. It uses a primal–dual budget pacer plus geometric forgetting on bandit statistics, and it tests a mid-stream price *drop* on one model and a later restore. The pacer’s cost signal is an EMA; the forgetting factor tracks shifts. What it does *not* show: a bake-off of LSTM/GRU against EWMA, log-ratio EWMA, adaptive EWMA, or a moving average as *cost calibrators*. The shock is one simulated step, not a grid of 2×–16× jumps or out-of-range tests. Quality and cost learning are bandit sufficient statistics, not a sequential network trained on cost ratios.

**Drift-Aware LLM Routing with Sparse Contexts and Shared Budgets (DR-Sparse).** Cheung Hao Lee, Patrick Wong. arXiv:2609.00662, 2026. https://arxiv.org/abs/2609.00662
Formulates non-stationary contextual routing with shared resource budgets. Reward and resource use are re-estimated on a rolling audit window; the controller uses pessimistic reward, optimistic cost, and a hard meter. The opened study is a *synthetic* panel with model updates, not a real or synthetic unit-price path, and not an LSTM-vs-EWMA comparison.

**Pathwise-Budgeted LLM Routing: Online Allocation with K-Bit Tail-Cost Learning (ADP-HT).** Hanzhang Qin, Sophie H. Yu, Yuewei Zhang, Zhi-Hai Zhang. arXiv:2611.05835, 2026. https://arxiv.org/abs/2611.05835
A budgeted contextual policy that learns success probabilities and *conservative cost estimates from coarsened response-length labels*, because the bill is known only after the call. This is close in spirit to “the cost head is the fragile part.” It assumes known prices and attacks length-tail uncertainty, not list-price jumps, and it does not compare LSTM with EWMA.

**Scout Before You Route: Predicting Task Success and Token Count from a Small LLM Prefill.** Aristides Milios, Christopher Pal. arXiv:2611.09028, 2026. https://arxiv.org/abs/2611.09028
Shows that per-query *output-length* (hence cost) prediction can save a lot versus pricing every query at a median length, especially for reasoning models. Predictors are probes on a small scout model’s prefill states; baselines include a MixLLM-style predictor. Prices are treated as known. No price-shock experiment and no EWMA/LSTM calibrator comparison. Useful support for the side observation that *prompt/current-request features* often explain more cost variation than temporal memory.

**MixLLM: Dynamic Routing in Mixed Large Language Models.** Xinyuan Wang, Yanchi Liu, Wei Cheng, Xujiang Zhao, Zhengzhang Chen, Wenchao Yu, Yanjie Fu, Haifeng Chen. NAACL 2025. https://arxiv.org/abs/2502.18482 and https://aclanthology.org/2025.naacl-long.545/
**Closest work on learned, continually updated cost prediction.** For each model it predicts quality and *response length*, then converts length to dollars with published unit prices. Length predictors are lightweight (MLP, random forest, or k-NN, chosen per model) and can be updated with continual / online training as queries and feedback change. What it does *not* show: an LSTM or GRU cost calibrator; a comparison with EWMA-style ratio calibration; or robustness when the *unit price itself* jumps. If prices are known and stable, MixLLM is solving a different problem (predict length from the query). If prices jump and the code still multiplies by the old price, the length model cannot fix the bill.

**QoS-Aware Brokering for LLM-as-a-Service: SLA-Constrained Routing with Drift Detection.** Okba Tibermacine, Chouki Tibermacine. IEEE ICWS 2026. Author PDF: https://ctiber.github.io/papers/2026/OT_CT_ICWS_2026.pdf
**Closest work that actually uses EWMA inside an LLM router.** After each call it updates EWMA trackers for quality, latency, *and cost* (Ĉ), prunes models that would break latency/cost SLAs, and uses two-sided CUSUM plus ε-greedy recovery to isolate *semantic* API degradation. The opened drift experiment is sudden quality degradation of an API, not a list-price multiplier shock. The paper argues EWMA is good for noisy physical metrics (latency, rate limits) and *not* enough, by itself, for noisy quality drift — hence CUSUM. It does not compare those EWMAs with an LSTM cost model.

**Dual-Pool Token-Budget Routing for Cost-Efficient and Reliable LLM Serving.** Xunzhuo Liu, Bowei He, Xue Liu, Andy Luo, Haichen Zhang, Huamin Chen. arXiv:2604.08075, 2026. https://arxiv.org/abs/2604.08075
Uses an *exponential moving average of a bytes-per-token ratio*, updated from `usage.prompt_tokens`, to estimate a request’s token budget and route it to a short or long vLLM pool. This is online EMA calibration, but of a tokenisation ratio for GPU-pool dispatch, not of a dollar cost multiplier across APIs, and there is no LSTM baseline. (A withdrawn duplicate, arXiv:2604.09613, was also opened; the live citation is 2604.08075.)

**BARouter: A Budget-adaptive Online Large Language Model Router Framework.** Lingkai Zu, Xiyue Peng, Xin Liu. The Web Conference (WWW) 2026. DOI 10.1145/3774904.3792725. Official abstract opened at https://luneresearch.com/papers/9312333a-4b75-473f-b70a-a907d38103d3 (ACM full text was not obtained).
The official abstract says BARouter adjusts the routing policy from estimated response quality, query costs, and real-time budget consumption, adapts to varying initial budgets and evolving input distributions, and has a sublinear-regret guarantee. **Unverified from the full paper:** how query costs are estimated, whether costs are calibrated online from receipts, whether prices are allowed to change, and whether any neural sequence model is compared with EWMA. Until the PDF is read, BARouter is the main unread risk for this literature claim.

---

## 2. LLM output-length and cost prediction (outside, or only loosely tied to, budgeted routing)

These papers predict how long a model will write, which is the usual way to predict a bill when unit prices are known. None of the opened texts compares LSTM/GRU with EWMA on a *cost-ratio* or *price-drift* task.

**S³: Increasing GPU Utilization during Generative Inference for Higher Throughput.** Yunho Jin, Chun-Feng Wu, David Brooks, Gu-Yeon Wei. arXiv:2306.06000, 2023 (later NeurIPS 2023, as reported on secondary pages; the page opened here is the arXiv abstract). https://arxiv.org/abs/2306.06000
Predicts output length so the scheduler can pack batches and avoid reserving a worst-case KV cache. The goal is serving throughput, not dollar calibration under changing API prices, and there is no EWMA baseline in the opened abstract.

**Response Length Perception and Sequence Scheduling: An LLM-Empowered LLM Inference Pipeline.** Zangwei Zheng, Xiaozhe Ren, Fuzhao Xue, Yang Luo, Xin Jiang, Yang You. arXiv:2305.13144, 2023; NeurIPS 2023 (venue stated in Qiu et al. 2024, which was opened). https://arxiv.org/abs/2305.13144
Asks the model itself to predict its response length, then batches similar lengths. Again, serving efficiency, not online cost-ratio calibration.

**Efficient Interactive LLM Serving with Proxy Model-based Sequence Length Prediction.** Haoran Qiu, Weichao Mao, Archit Patke, Shengkun Cui, Saurabh Jha, Chen Wang, Hubertus Franke, Zbigniew Kalbarczyk, Tamer Başar, Ravishankar Iyer. 5th International Workshop on Cloud Intelligence / AIOps, co-located with ASPLOS 2024. https://arxiv.org/abs/2404.08509
A light proxy model predicts output length for speculative shortest-job-first scheduling. No monetary price-drift study.

**BurstGPT: A Real-World Workload Dataset to Optimize LLM Serving Systems.** Yuxin Wang, Yuhan Chen, Zeyu Li, Xueze Kang, Yuchu Fang, Yeju Zhou, Yang Zheng, Zhenheng Tang, Xin He, Rui Guo, Xin Wang, Qiang Wang, Amelie Chi Zhou, Xiaowen Chu. arXiv:2401.17644, 2024. https://arxiv.org/abs/2401.17644
The 10.31M-request Azure OpenAI trace used in our experiment. It documents burstiness, conversation structure, request–response length statistics, and failures. It does *not* itself forecast costs, compare LSTM with EWMA, or study list-price changes. Costs in our experiment are estimated from its token counts, not taken from invoices.

---

## 3. General forecasting: simple methods versus LSTMs, including under change

These papers do not study LLM routing. They are the right *analogy* for the pattern we observed: a neural model can win when the process is stable or in-distribution, while exponential smoothing and other simple/adaptive statistical methods are often competitive and more robust, and hybrids sometimes win outright.

**Statistical and Machine Learning forecasting methods: Concerns and ways forward.** Spyros Makridakis, Evangelos Spiliotis, Vassilios Assimakopoulos. *PLOS ONE* 13(3): e0194889, 2018. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0194889
On 1,045 monthly M3 series, popular ML methods (including neural nets) were *dominated* by eight traditional statistical methods on both accuracy measures and all horizons, and were much more expensive to run. This is not an LLM paper and is older than modern large-scale deep forecasters, but it is direct evidence against assuming “LSTM will beat EWMA.”

**The M4 Competition: 100,000 time series and 61 forecasting methods.** Spyros Makridakis, Evangelos Spiliotis, Vassilios Assimakopoulos. *International Journal of Forecasting* 36(1): 54–74, 2020. https://ideas.repec.org/a/eee/intfor/v36y2020i1p54-74.html (abstract page opened; ScienceDirect full text timed out).
A large open bake-off of statistical and ML/deep methods, including prediction intervals. The opened abstract describes the design and that it reports top methods and computational requirements; it does not, on the abstract page alone, spell out the LSTM-vs-smoothing ranking.

**A hybrid method of exponential smoothing and recurrent neural networks for time series forecasting.** Slawek Smyl. *International Journal of Forecasting* 36(1): 75–85, 2020. https://ideas.repec.org/a/eee/intfor/v36y2020i1p75-85.html
The **winning M4 submission**, opened at the abstract page: a hybrid that mixes a standard exponential-smoothing model with LSTMs. This is the most important forecasting citation for the thesis: even when a recurrent net helped, it won *together with* exponential smoothing, not as a pure LSTM that replaced it.

**Statistical, machine learning and deep learning forecasting methods: Comparisons and ways forward.** Spyros Makridakis, Evangelos Spiliotis, Vassilios Assimakopoulos, Artemios-Anargyros Semenoglou, Gary Mulder, Konstantinos Nikolopoulos. *Journal of the Operational Research Society* 74(3): 840–859, 2022 (published online 5 September 2022). https://www.tandfonline.com/doi/full/10.1080/01605682.2022.2118629
Extends the 2018 study to deep-learning models (GluonTS). Combinations of DL models can beat most standard statistical and ML models, especially on monthly series and long horizons, but at a large compute cost. This softens the 2018 “ML always loses” claim without overturning the practical point that gains are uneven and expensive. The opened page is the journal abstract (full text is paywalled).

**Handling Concept Drift in Global Time Series Forecasting.** Ziyi Liu, Rakshitha Godahewa, Kasun Bandara, Christoph Bergmeir. arXiv:2304.01512, 2023. https://arxiv.org/abs/2304.01512
Argues that ML forecasters assume too much stationarity, and proposes adaptive weighting of a “recent data” model and an “all data” model under concept drift. The base learner is LightGBM, not an LSTM-vs-EWMA comparison. Useful only as background that distributional breaks hurt learned forecasters unless they are explicitly adapted.

**Predicting Amazon Spot Prices with LSTM Networks.** Matt Baughman, Christian Haas, Rich Wolski, Ian Foster, Kyle Chard. ScienceCloud 2018 (workshop at HPDC), ACM, 2018. https://labs.globus.org/pubs/Baughman_ScienceCloud_2018.pdf
An LSTM vs ARIMA comparison on historical AWS spot prices. The abstract claims the LSTM can reduce *training error* by as much as 95%. That wording is a caution: a training-error gain is not the same as a fair test-set win under a later pricing-regime change (AWS later changed the spot process). It does not study LLM API prices and is not an EWMA comparison.

---

## 4. What this does and does not support

**Supported by the opened literature.**

- Budget-constrained and even *price-shift-aware* LLM routing already exists (ParetoBandit; also PILOT, DR-Sparse, BARouter at abstract level). Online cost or resource tracking with EMA/EWMA or rolling windows already exists (ParetoBandit’s cost EMA; ICWS EWMA of Ĉ; Dual-Pool EMA of a token ratio; DR-Sparse rolling resource estimates). Learned per-query *length/cost* predictors, sometimes updated continually, already exist (MixLLM, Scout, ADP-HT, BEST-Route’s training-set average).
- Therefore “we built a router that predicts cost and stays on budget” is **not** a novelty claim.
- I did **not** find, in any opened paper, the specific experiment: LSTM/GRU vs EWMA-family *receipt calibration* of a cost multiplier, under stable prices and under in-range and out-of-range price shocks.
- The general forecasting record (Makridakis 2018; Smyl’s M4 winner) is consistent with our pattern: a neural net may improve in-distribution accuracy; a simple or hybrid smoother is the safer default when the process can jump.

**Not shown by prior work, and fair to report as our measurement (with the usual limits).**

- Under *stable* prices, a small LSTM can beat log-ratio EWMA on cost error, but much of that comes from current prompt length rather than temporal memory (MixLLM and Scout already emphasise per-query length; they do not run this ablation against EWMA).
- Under *sudden unit-price shocks*, a plain LSTM/GRU trained on the old regime can fail to adapt, while EWMA-style methods recover.
- A shock-augmented LSTM can look best *inside* its trained shock range and still lose, and recover slowly, on larger unseen shocks.
- Limits that must stay in the write-up: costs are estimated, not invoiced; shocks are synthetic; BurstGPT has only two models and no quality labels, so the routing implication is about spending control, not quality at matched spend.

**How to say it in the thesis (plain wording).**

> Several budgeted routers already update a cost or resource estimate online, and MixLLM-style methods already learn to predict length. What we did not find in the literature is a head-to-head test of a learned sequential calibrator against simple receipt statistics when *unit prices* jump. In our test the LSTM won while prices were steady and failed when they jumped outside the range it had seen. That is evidence for keeping simple online calibration as the practical method, and for treating the LSTM as a checked and only partly successful alternative, not as a new router.

**Still unverified / open risks.**

- BARouter (WWW 2026) full text unread.
- Some 2026 arXiv items (ParetoBandit, DR-Sparse, Scout, ADP-HT, LLMRouter, OrcaRouter) may be unreviewed preprints; cite them as such.
- Searches cannot prove a negative. If a paper later shows the same bake-off, this claim should be narrowed.
- I did not obtain the M4 long paper beyond its RePEc abstract; the M4 *winner* claim is taken from Smyl’s opened abstract, not from a full read of Makridakis et al. 2020.
- AutoMix’s NeurIPS 2024 venue was seen in search results; the page opened for content was the arXiv abstract.

