# Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength

**What this file is.** A plain-English research summary for reading, written 30 November 2026, Asia/Calcutta (IST). It is not thesis or paper prose. Official documents and the repository were not edited.

**How numbers are treated.** Every figure is copied from an existing file, or from a user-pasted report that is marked as unverified. Smoke-test outputs are not quoted as results. No number was invented.

---

## Source key

Cite these short labels after each figure.

| Label | File |
|---|---|
| paper.md | `/workspace/bicar_final/paper/paper.md` |
| evidence.md | `/workspace/bicar_final/paper/evidence.md` |
| VERIFICATION_REPORT.md | `/workspace/bicar_final/final_review/VERIFICATION_REPORT.md` |
| headline_spend_quality.csv | `/workspace/bicar_final/results_combined/headline_spend_quality.csv` |
| ANALYSIS.md | `/workspace/bicar_final/results_combined/ANALYSIS.md` |
| paper/review.md | `/workspace/bicar_final/paper/review.md` |
| LITERATURE.md | `/workspace/bicar_final/literature/LITERATURE.md` |
| lit_review_full.md | `/workspace/bicar_final/lit_review/lit_review_full.md` |
| GUIDE.md | `/workspace/bicar_final/GUIDE.md` |
| EXAMINER.md | `/workspace/bicar_final/review/EXAMINER.md` (older than the 5-seed matched-step runs; not used as current results) |
| README_lstm / README_unseen / README_hybrid / README_tcn | `/workspace/bicar_final/lstm_calibration/README.md`, `README_unseen_shock.md`, `README_hybrid.md`; `/workspace/bicar_final/tcn_calibration/README_tcn.md` |
| README_adaptive / README_lgbm / README_ft | `/workspace/bicar_final/adaptive_repair/README.md`; `/workspace/bicar_final/lgbm_controller/README.md`; `/workspace/bicar_final/finetune_predictor/README.md` |

**MAIN Colab uploads** (mode MAIN, 1,000,000 BurstGPT rows). The user uploaded these on 30 November 2026 (IST). They live as attachments, not under `lstm_calibration/` (those folders hold only smoke tests). Original names and SHA-256 prefixes:

| Short name | Attachment prefix | When received (IST) |
|---|---|---|
| LSTM_VERDICT.txt | `5a78a054…` | 09:11 |
| LSTM_metrics.csv | `db7e075e…` | 09:11 |
| LSTM_recovery.csv | `29a68510…` | 09:11 |
| LSTM_bootstrap.csv | `37fa4c44…` | 09:11 |
| LSTM_stat_tuning.csv | `85f7f3aa…` | 09:11 |
| LSTM_nn_grid.csv | `3e7b8a0b…` | 09:11 |
| UNSEEN_VERDICT.txt | `ec9cdcef…` | 09:28 |
| UNSEEN_recovery.csv | `3ba0956d…` | 09:28 |
| UNSEEN_bootstrap.csv | `724d63c3…` | 09:28 |
| HYBRID_VERDICT.txt | `f4c98779…` | 10:05 |
| HYBRID_metrics.csv | `a8b96478…` | 10:05 |
| HYBRID_selection.json | `4d62523c…` | 10:05 |
| TCN_VERDICT.txt | `282d338c…` | 11:33 |
| TCN_metrics.csv | `7f5cff98…` | 11:33 |
| TCN_recovery.csv | `b3f82cad…` | 11:33 |
| TCN_bootstrap.csv | `479adb9f…` | 11:33 |
| TCN_prereg.txt | `3b8b52f4…` | 11:33 |

**Omega repair report.** The user pasted this in chat turn t180u (30 November 2026). A file copy was not found on this machine. Those figures are marked **reported, not yet verified**.

---

## 1. Problem in simple words

You have many AI models. Each question must be sent to one of them. Answers cost money, usually by the token. You also have a budget: average spend per question must stay close to a limit.

A **router** looks at the question and picks a model. It guesses two things before it sees the bill: how good the answer will be, and how much it will cost. After the bill arrives, a **budget controller** can raise or lower a penalty for expensive models. That is **budget pacing**.

Two things can make the cost guess wrong:

1. **Price drift.** Providers change list prices over weeks and months.
2. **Domain shift.** The questions change. Maths problems may need longer answers than the ones used in training, so they cost more.

**Receipt calibration** is a second, per-model correction. After each bill it compares the true cost with the guess for that model, and updates a multiplier. If a model keeps costing twice the guess, future guesses for that model are doubled. The pacer only sees total spend. Calibration sees each model separately. (paper.md §§1–2; evidence.md §1)

The official question: once a budget-paced router already reacts to total spending, what does per-model receipt calibration add — for staying in budget, and for answer quality — when prices drift, when the domain is unseen, and when the quality predictor is made stronger? (evidence.md §1)

The official title is unchanged. It is the title of this summary.

---

## 2. Router + calibration setup

The reference method is the **Budget-Paced Router (BPR)**, with optional receipt calibration. Older notebooks labelled a calibrator “ADP-HT”. That name was a misnomer and is not Qin et al.’s method. (paper.md §4.1; LITERATURE.md §6; evidence.md §2)

**Choice rule.** For each question the router picks the model with the highest score:

> quality guess − λ × (calibrated cost guess) / s

λ (lambda) is a spending penalty. It starts at 0. s (called `bscale`) is a scale: budget minus the mean cheapest predicted cost. (evidence.md §2)

**Pacer update.** After the bill:

> λ ← clip( λ + η × (bill − budget) / s , 0, 200 )

η (eta) is the step size, also called controller speed. If the bill is above the budget, λ goes up, and expensive models look worse next time. (evidence.md §2)

**Two speeds.**

- **tuned:** chosen on validation from {0.001, 0.002, 0.005, 0.01, 0.02, 0.05}. The rule was: highest validation quality with budget ratio ≤ 1.05. Observed choices were 0.001–0.01. 0.02 and 0.05 were never chosen. In run 1, 0.001–0.005 were chosen in 64 of 65 folds, and 0.01 once (counts 0.001×39, 0.002×19, 0.005×6, 0.01×1). (evidence.md §2; paper.md §3.3; paper/review.md; VERIFICATION_REPORT.md)
- **0.08:** a fixed fast value, not chosen on validation. (evidence.md §2)

**Calibrators.** (evidence.md §2)

| Name | What it does |
|---|---|
| None | No per-model correction. |
| EWMA | For the chosen model: multiplier ← 0.9 × old + 0.1 × (bill / guess), then clipped to [0.1, 10]. |
| LogRatio | Learns log(bill / guess) per model. Step size 0.5 / √count. Clip ±ln 10. Can reset to a recent median when error variance is high. Has a small pull between models with similar training cost. |
| LogRatioFrozen | LogRatio with weights fixed at 0. A sanity check; it must match None. |
| Oracle | The router is given the true per-request cost. Diagnostic only. Its scale s also uses true costs, so it is not a fair upper bound. |

**Budgets.** For tightness levels bf in {0.10, 0.20, 0.35, 0.50, 0.70}:

> b = cheapest + bf × (dearest − cheapest)

These use *predicted* costs on a sizing slice of the held-out domain. (evidence.md §2)

**How success is measured.** Budget ratio = mean realised cost ÷ b. An **overrun** is a ratio > 1.05. Quality is compared at **matched spend**: the gap between two policies’ quality–spend curves over the spend they share. This uses 5 budget points and a monotone envelope. Method credited to Static Before Smart and RouterBench. (evidence.md §2; paper.md Table 2)

**Decision rules** for the η confound, ExtraTrees, the hard guard, and MiniLM were written in the notebooks before the runs. (evidence.md §2)

---

## 3. Data and costs

### 3.1 xRouteBench (the main routing study)

- Dataset: Hugging Face `ulab-ai/xRouteBench`, revision `ea4b6e1b…`. (evidence.md §2)
- 18 candidate models. 13 task domains: AIME 2020–2024, ARC-Challenge, BoolQ, CommonsenseQA, GSM8K, HellaSwag, HumanEval, MATH, MBPP, MMLU, MMLU-Pro, OpenBookQA, SQuAD. (evidence.md §2; VERIFICATION_REPORT.md)
- **LODO:** each domain is held out in turn. Train on the other 12 (80/20 train/validation, split seed 707 fixed). Shuffle the held-out domain with seed `707 + crc32(domain) % 1000`. First 20% (at least 40 rows) is the sizing slice. The rest is the evaluation stream. (evidence.md §2)
- Evaluation stream sizes: AIME 79, ARC-Challenge 759, BoolQ 360, CommonsenseQA 360, GSM8K 760, HellaSwag 360, HumanEval 108, MATH 760, MBPP 670, MMLU 760, MMLU-Pro 450, OpenBookQA 760, SQuAD 360. Total **6,546** requests per (seed, scenario, budget, policy). (evidence.md §2; VERIFICATION_REPORT.md)
- Quality labels are archived correctness. There are no live LLM calls. (evidence.md §5; paper.md §4.4)
- Quality predictor: “ValStacked” (validation-weighted stacked ensemble). Cost predictor: validation-selected, shrunk log-cost regression. (evidence.md §2)
- Seeds: 5 training seeds (707, 808, 909, 1010, 1111). Only the training seed varies. The split is fixed. This is not a multi-split study. (evidence.md §2)

**xRouteBench costs in the stationary scenario** are the dataset’s recorded costs. **Real-price replay** applies OpenRouter advertised prices (public `jvrck/openrouterlist` snapshots) through each request’s token counts, relative to the window-start price. Stream position is mapped evenly onto the window’s days. Windows: W1 2025-09-01 to 2025-12-31; W2 2026-08-01 to 2026-11-27; W3 2026-01-01 to 2026-04-30. These are advertised prices, partly host switches. They are a stress path, not a billing audit. The windows were chosen by the analyst, not pre-registered. W3 is not a control. Stationary is the control. (evidence.md §§2–5; paper.md §4.4)

### 3.2 BurstGPT (the later calibrator tests)

- Real traffic: BurstGPT (HPMLL, CC-BY-4.0, KDD 2025, arXiv 2401.17644). Azure OpenAI ChatGPT and GPT-4 requests, with real timestamps and token counts. The notebooks use the `without_fails` files. (README_lstm; README_tcn)
- MAIN runs use the first 1,000,000 rows, split by time into 70% train, 15% validation, 15% test (150,000 test rows). FULL mode would use files 1+2, about 5.19 million rows over 121 days. That FULL run is not reported here. (LSTM_VERDICT.txt; README_lstm)
- **Estimated, not invoices:** cost = tokens × OpenAI 2023 public list price. gpt-3.5-turbo $0.0015 / $0.002 per 1K input/output (13 June 2023 post). gpt-4-8k $0.03 / $0.06 per 1K (GPT-4 launch price). (LSTM_VERDICT.txt; README_lstm)
- Price jumps, cuts, and ramps in these tests are **synthetic**, applied only in the test period, and labelled as such. (README_lstm; README_unseen)
- BurstGPT has no answer-quality labels. Any router result there is about spending only. (README_lstm)
- Bills are assumed to arrive at once. There is no billing delay. (README_lstm)
- The two-model router assumes a request would use the same tokens on either model. That is a counterfactual assumption. (README_lstm)

---

## 4. Main BiCaR results (xRouteBench routing)

These are the official 5-seed, 13-domain, matched-step findings. They were checked against the result files in VERIFICATION_REPORT.md. Two cloud runs exist. They are not bit-identical: 617 of 13,000 overrun flags differ, because predictor training was not frozen. Overall conclusions agree. Quote aggregates, not single cells, except the W3 GSM8K tail, which repeated at all five seeds in both runs. (paper.md §4.3; VERIFICATION_REPORT.md)

**Run sizes.** Run 1: 10 policies × 4 scenarios × 13 domains × 5 seeds × 5 budgets = 13,000 runs. Run 2: the same matched-step arm again (13,000), plus a hard-guard arm (13,000) and an ExtraTrees arm (10,400). MiniLM: 6 predictors × 3 policies (23,400); its ValStacked rows are bit-identical to run 2. (evidence.md §2)

### 4.1 How much prices actually moved

| Window | Models whose price changes (of 18) | Stream cost vs Stationary (min–max across domains; mean) | Peak model factor | Deepest cut |
|---|---:|---|---:|---:|
| W1 | 11 | 1.272–1.631; mean 1.459 | 8.43× | 0.278× |
| W2 | 6 | 1.035–1.114; mean 1.065 | 5.43× | 0.256× |
| W3 | 8 | 1.075–1.159; mean 1.112 | 2.32× | 0.201× |

(evidence.md §3.1; VERIFICATION_REPORT.md)

W1 has the biggest stream-cost rise (mean +46%). W2 is the mildest (mean +6.5%). Stationary has no price change. (evidence.md §4)

### 4.2 Overruns: speed does most of the work

Overrun rate (% of runs with ratio > 1.05) and worst ratio, run 1, seed-level mean [95% t-interval]. (evidence.md §3.2; headline_spend_quality.csv; paper.md Table 1, as checked in VERIFICATION_REPORT.md)

| Scenario | None@tuned | None@0.08 | EWMA@0.08 | LogRatio@0.08 |
|---|---|---|---|---|
| Stationary | 24.6% [20.1, 29.1], worst 1.637 | 2.5% [0.8, 4.2], 1.214 | 0.6% [−0.4, 1.7], 1.069 | 1.8% [0.2, 3.4], 1.198 |
| W1 | 29.2% [22.2, 36.2], 1.860 | 2.2% [1.1, 3.2], 1.199 | 2.5% [0.3, 4.6], 1.198 | 0.6% [−0.4, 1.7], 1.193 |
| W2 | 42.8% [37.6, 47.9], 1.847 | 3.7% [1.5, 5.9], 1.116 | 1.2% [−0.4, 2.8], 1.066 | 1.8% [0.2, 3.4], 1.200 |
| W3 | 31.4% [26.8, 36.0], 2.582 | 4.0% [3.0, 5.0], 2.373 | 1.8% [0.2, 3.4], 1.062 | 2.8% [−0.1, 5.6], 1.121 |

Points to keep:

- Overrun under None@tuned does **not** track drift size. Stationary already overruns 24.6%. W2 is the mildest drift but has the highest rate (42.8%). (evidence.md §4)
- Changing only the speed, None@tuned → None@0.08, cuts pooled overruns by 28.9 pp [−32.8, −25.1]. That is the big effect. Rates fall to 2.2–4.0%. (paper.md §3.3; VERIFICATION_REPORT.md)
- Mean budget ratio: tuned-η policies about 1.03–1.08×; η = 0.08 policies about 0.89–0.94× (they spend a bit under budget on average). (evidence.md §3.2; ANALYSIS.md)
- Adding LogRatio but keeping the slow tuned speed: overrun change −7.3 pp [−15.2, +0.5], which includes 0. Worst ratio stays 1.61–1.66×. Calibration without a fast enough controller does not cap spend. (paper.md §3.3; evidence.md §3.2)
- Oracle@tuned still overruns 19.7–23.4% of runs (worst 1.52–1.63×). Perfect costs are not enough if the pacer is slow. (evidence.md §3.2; VERIFICATION_REPORT.md)
- An earlier in-domain run (3 seeds) never overran (worst 1.01). So the budget risk showed up under domain shift, not in that in-domain real-price run. (VERIFICATION_REPORT.md; paper.md §4.1)

### 4.3 At the same fast speed, calibration removes a tail failure

Pre-registered η-confound test, None@0.08 minus LogRatio@0.08 overrun: +1.31 pp [+0.26, +2.35] in run 1; +2.31 pp [+0.84, +3.78] in run 2. Label: CALIBRATION ADDS (worst None@0.08 = 2.373 > 1.15, and the interval excludes 0). EWMA@0.08 vs None@0.08 in run 1: −1.54 pp [−2.76, −0.32]. LogRatio vs EWMA at 0.08: +0.23 pp, interval includes 0. (evidence.md §3.3; VERIFICATION_REPORT.md)

**The tail.** None@0.08 reaches 2.373× (run 2: 2.372×) on W3 / GSM8K / bf 0.10 at all five seeds. Same cell: bf 0.20 ≈ 1.29×; bf ≥ 0.35 ≈ 1.01×. LogRatio@0.08 and EWMA@0.08 on that cell: 1.006–1.010× in evidence.md §3.3; paper.md §3.4 gives 1.005–1.010×; Oracle@0.08 ≈ 0.996× (paper: 0.994–0.999). The budget was achievable. (evidence.md §3.3; paper.md §3.4; VERIFICATION_REPORT.md)

Run 1 overrun counts (1,300 runs each): None@0.08 40 (25 of them GSM8K); LogRatio@0.08 23; EWMA@0.08 20. Neither calibrator overran on GSM8K. Remaining overruns were mostly HumanEval (n_eval 108), worst ≈ 1.20×, including Oracle@0.08. In run 1, LogRatio@0.08 had more HumanEval overruns than None@0.08 (17 against 12); in run 2 it had fewer (12 against 22). (evidence.md §3.3; paper.md §3.4; VERIFICATION_REPORT.md)

### 4.4 Quality at matched spend, and the GSM8K concentration

Percentage points, 5-seed mean [95% t-interval]. Positive means the first policy is more accurate for the same spend. (paper.md Table 2; evidence.md §3.4; VERIFICATION_REPORT.md, including recompute3.json)

| Comparison | Run 1 | Run 2 |
|---|---|---|
| LogRatio@0.08 − None@0.08 | +0.62 [+0.48, +0.76] | +0.61 [+0.41, +0.80] |
| … of which GSM8K only | +8.35 [+8.05, +8.65] | +8.79 [+7.71, +9.86] |
| … of which other 12 domains | −0.03 [−0.15, +0.10] | −0.08 [−0.23, +0.07] |
| EWMA@0.08 − None@0.08 | +0.56 [+0.51, +0.61] | +0.59 [+0.52, +0.66] |
| LogRatio@0.08 − EWMA@0.08 | +0.06 [−0.05, +0.16] | +0.02 [−0.16, +0.19] |
| None@0.08 − None@tuned | −0.16 [−0.33, +0.02] | −0.14 [−0.24, −0.05] |
| Oracle@tuned − None@tuned | +0.94 [+0.77, +1.11] | +1.03 [+0.89, +1.17] |

The average +0.6 pp is almost all GSM8K. Over the other 12 domains it is about zero. Single domains still moved a little, from −0.65 pp (MATH) to +0.56 pp (HumanEval). For four domains the seed interval did not include zero: HumanEval +0.56, MMLU-Pro +0.18, MATH −0.65, OpenBookQA −0.21 pp. A domain-cluster bootstrap in run 1 gives [−0.16, +1.98], which includes zero. So the average gain is not a general effect across domains. (paper.md §3.5; VERIFICATION_REPORT.md)

The Oracle, with perfect costs, is only about 0.9–1.0 pp above None at the slow step. There is no large quality prize waiting for better cost knowledge. (paper.md §3.5)

### 4.5 Stronger predictors and a hard guard did not help

- ExtraTrees domain-balanced minus the ExtraTrees reference, None@tuned: −0.05 pp [−0.35, +0.25]. No detectable gain. An earlier exploratory +0.58 pp lies outside this interval. (paper.md §3.6; evidence.md §3.5)
- MiniLM+ET100 minus ET100_ref, None@tuned: −0.93 pp [−1.01, −0.85], all 5 seeds negative. Worse. MiniLM+Ridge about −1.8 to −2.1 pp. MiniLM+TF+ET100 ties (about −0.1 to −0.2 pp, mostly including 0). Domain exceptions: MATH +2.89 [+1.71, +4.07]; MBPP −6.05 [−6.61, −5.50]. (evidence.md §3.5; paper.md §3.6)
- Every predictor head still has the W3 GSM8K bf 0.10 tail at about 2.36–2.37× under None@0.08. LogRatio@0.08 cuts it to about 1.00–1.02× for every head. (paper.md §3.6; evidence.md §3.5)
- Held-out cost-predictor log-cost R², 65 folds: median 0.06; negative in 30 of 65; GSM8K median −8.2. (paper.md §3.6; VERIFICATION_REPORT.md. evidence.md also reports mean −0.695 and median +0.060, marked “to recompute”; the paper figure is the one later verified.)

**Hard pre-call guard** (run 2): 0 overruns in 13,000 runs; max ratio 0.999997. Quality cost for None@tuned: −4.24 pp [−4.48, −4.01] at the same budget, −3.97 [−4.25, −3.70] at matched spend. Verdict: COSTLY. Guard on LogRatio@0.08: −1.76 pp [−2.11, −1.41] matched spend (paper also reports a 1.97 pp same-budget loss on top of LogRatio@0.08). Refusals 0.01%. For LogRatio@0.08 the loss came mainly from a length-cap rule: answers longer than a training 99th-percentile cap were billed at the cap and scored 0, which happened to 4.1% of calls. None@tuned + guard vs LogRatio@0.08 (no guard), matched spend: −4.58 pp [−4.68, −4.48]. (evidence.md §3.6; paper.md §3.6; VERIFICATION_REPORT.md)

### 4.6 Practical reading of the main study

Tune the controller speed first. Add simple receipt calibration as a cheap safety layer. Do not expect a better quality predictor to fix budget overruns. The average quality gain is a GSM8K effect. The router is built from existing parts. The contribution of this part is the measurement. (paper.md §§4–5; VERIFICATION_REPORT.md)

An older official abstract still claimed a retracted Theorem 1. That theorem is not claimed in this paper. Editing the official abstract needs approval and has not been done here. (evidence.md §5; VERIFICATION_REPORT.md; EXAMINER.md Q14, as a historical warning)

---

## 5. Learned vs simple calibrators (BurstGPT MAIN runs)

These tests ask a different question: can a small learned model correct cost guesses better than simple smoothers, including after synthetic price shocks? Costs are estimated. Shocks are synthetic. There is one trace and two models. (README_lstm)

All figures in this section come from the user-uploaded MAIN zips (1,000,000 rows), not from the smoke folders.

**Shared protocol.** Base guess = input tokens × price + training-set mean output length × price. Each method outputs a correction *before* it sees the bill. Then the (estimated) cost is revealed. Tuning uses validation only. EWMA α = 0.1 was selected on stable validation cost-MAE (LSTM_stat_tuning.csv). The official LSTM config, also used later as a frozen baseline, is hidden=16, window L=50, learning rate 0.001, direct head (lowest LSTM-grid validation MAE 0.000684; LSTM_nn_grid.csv; README_hybrid; TCN_prereg.txt).

MAE below is mean absolute error in milli-USD (mUSD). Intervals are 95% paired block-bootstrap CIs.

### 5.1 LSTM vs log-ratio EWMA (MAIN)

Pre-registered rule, in short: the LSTM must be better on stable prices, and not significantly worse after shocks, and not materially worse on router overruns. (LSTM_VERDICT.txt)

**Stable prices (whole test period).**

| Method | MAE (mUSD) | vs LogEWMA |
|---|---:|---|
| NoCalib | 2.157 | — |
| LastRatio | 1.036 | — |
| AdaptiveEWMA | 0.887 | +0.22% (CI includes 0) |
| LogEWMA | 0.885 | (reference) |
| MovingAvg | 0.847 | −4.35% |
| EWMA | 0.842 | −4.89% |
| LSTM-noCurInput | 0.819 | −7.48% [−0.0949, −0.0398] |
| LSTM-shockAug | 0.583 | −34.18% [−0.379, −0.235] |
| GRU | 0.520 | −41.29% [−0.451, −0.288] |
| LSTM | 0.514 | −41.98% [−0.459, −0.292] |

(LSTM_metrics.csv, part=`test`; LSTM_bootstrap.csv; LSTM_VERDICT.txt)

The official LSTM is 42% more accurate than LogEWMA when prices are steady. Criterion 1: PASS. Almost all of that gain vanishes if the current input length is removed (−7.48% left). So most of the stable-price gain is the extra feature, not sequence memory. (LSTM_VERDICT.txt; LSTM_bootstrap.csv)

**After synthetic jumps (post-shock MAE vs LogEWMA).** All FAIL the “not worse after shocks” rule. (LSTM_VERDICT.txt; LSTM_bootstrap.csv)

| Shock | LSTM vs LogEWMA | GRU vs LogEWMA |
|---|---|---|
| 2× | +105.53% [+0.729, +1.066] | +103.80% [+0.723, +1.037] |
| 4× | +202.10% [+2.845, +4.029] | +180.09% [+2.538, +3.593] |
| 8× | +266.98% [+7.607, +10.556] | +223.10% [+6.258, +8.979] |

Post-shock MAE, mUSD (LSTM_metrics.csv, part=`post_shock`):

| Method | 2× | 4× | 8× |
|---|---:|---:|---:|
| EWMA | 0.766 | 1.533 | 3.069 |
| LogEWMA | 0.837 | 1.678 | 3.360 |
| AdaptiveEWMA | 0.861 | 1.721 | 3.443 |
| LSTM-shockAug | 0.564 | 1.146 | 2.501 |
| LSTM | 1.721 | 5.068 | 12.332 |
| NoCalib | 1.548 | 5.223 | 12.718 |

LSTM-shockAug, trained with labelled random multipliers, beat LogEWMA on the 8× jump: −25.59% [−1.127, −0.627]. (LSTM_VERDICT.txt; checks file notes the same percentage.) The plain LSTM did not recover (recovery recorded as infinite). Router-overrun criterion: PASS. (LSTM_VERDICT.txt; LSTM_recovery.csv)

**Verdict:** LSTM/GRU advantage not shown. Prefer the simpler method. Scope: one public trace, two models, estimated costs, synthetic multipliers, a 2-arm spending-only router. (LSTM_VERDICT.txt)

**Notebook recovery times** (requests until the notebook’s recovery score fires). These are the MAIN file’s own recovery numbers. Section 6 explains why this score was later criticised.

| Shock | EWMA | LogEWMA | AdaptiveEWMA | MovingAvg | LSTM | LSTM-shockAug |
|---|---:|---:|---:|---:|---:|---:|
| 2× | 148 | 4,869 | 137 | 134 | inf | 0 |
| 4× | 4,876 | 4,869 | 95 | 63 | inf | 5,777 |
| 8× | 4,876 | 4,869 | 63 | 61 | inf | 5,304 |

(LSTM_recovery.csv)

### 5.2 Shock-augmented LSTM on held-out shapes (MAIN)

Training augmentation (unchanged, and checked): half of training sequences get one step change, multiplier log-uniform on [0.25×, 10×]. So 0.5×, 0.25×, and single-model 4× steps are **in-range**, not truly unseen. Strictly unseen: 16×, 0.1×, the 4×-then-back pattern, and slow ramps to 8× and down to 0.25×. (README_unseen; UNSEEN_VERDICT.txt)

Pass rule, written first: the test fails if, on any held-out scenario, LSTM-shockAug’s post-shock error is significantly worse than any of LogEWMA, EWMA, MovingAvg, or AdaptiveEWMA. (README_unseen)

| Scenario | In-range? | vs hardest simple (EWMA), relative | Reading |
|---|---|---|---|
| U1 cut 0.5× | in-range | −18.1% [−0.0477, −0.0220] | better than all 4 |
| U2 cut 0.25× | in-range | −9.8% [−0.0163, −0.0028] | better than all 4 |
| U3 jump 16× | **out** | +17.5% [+0.699, +1.444] | significantly worse than EWMA, MovingAvg |
| U4 cut 0.1× | **out** | +149.9% [+0.0488, +0.0753] | significantly worse than all 4 |
| U5 revert 4× | out | −28.9% [−0.376, −0.206] | better than all 4 |
| U6 GPT-4-only 4× | in-range | −23.2% [−0.357, −0.191] | better than all 4 |
| U7 ChatGPT-only 4× | in-range | −29.9% [−0.275, −0.174] | better than all 4 |
| U8 ramp up 8× | out | −24.9% [−0.552, −0.328] | better than all 4 |
| U9 ramp down 0.25× | out | −23.4% [−0.0726, −0.0388] | better than all 4 |

(UNSEEN_VERDICT.txt; UNSEEN_bootstrap.csv)

Recovery flag (shockAug slower than 2× the best simple method; does not decide the verdict): U1, U2, U3, U4, U5, U6, U7. Legacy recovery requests, selected rows (UNSEEN_recovery.csv):

| Scenario | EWMA | AdaptiveEWMA | MovingAvg | LSTM-shockAug |
|---|---:|---:|---:|---:|
| 8× (reference) | 4,876 | 63 | 61 | 5,304 |
| 0.5× cut | 148 | 971 | 134 | 4,398 |
| 0.25× cut | 2,889 | 4,867 | 956 | 33,586 |
| 16× jump | 4,876 | 4,867 | 956 | 20,388 |
| 0.1× cut | 4,876 | 4,867 | 956 | inf |

**Verdict: FAIL.** The shock-augmented LSTM does not generalise to the 16× jump or the 0.1× cut. Simple online calibration remains the safer method for unseen shocks. (UNSEEN_VERDICT.txt)

### 5.3 Hybrid LSTM + online smoother (MAIN)

A frozen LSTM gives the base guess. A simple filter then corrects only that LSTM’s mistakes (actual / LSTM prediction). The official hybrid is chosen on stable validation: **H[LSTM+LogEWMA]**. (HYBRID_selection.json; HYBRID_VERDICT.txt)

Pass rule: the best hybrid must be significantly better than the best simple method on stable prices, and never significantly worse than the best simple method on any shock. “Best simple” is chosen on test in each scenario (deliberately strict). (README_hybrid)

- Stable: official hybrid vs best simple (EWMA) −38.7% [−0.409, −0.253]. PASS. (HYBRID_VERDICT.txt; HYBRID_metrics.csv: hybrid MAE 0.516 vs EWMA 0.842)
- Shocks: significantly worse than EWMA on **12 of 13** shock scenarios. The exception is C_drift: −3.9% [−0.187, +0.065], not significant. (HYBRID_VERDICT.txt)

| Shock | Official hybrid vs EWMA |
|---|---|
| 2× | +21.3% [+0.067, +0.272] |
| 4× | +68.2% [+0.725, +1.457] |
| 8× | +106.1% [+2.341, +4.371] |
| 0.5× cut | +28.6% [+0.018, +0.104] |
| 0.25× cut | +168.8% [+0.098, +0.244] |
| 16× | +133.0% [+5.945, +10.810] |
| 0.1× cut | +479.5% [+0.120, +0.287] |
| revert 4× | +86.0% [+0.558, +1.196] |
| GPT-4-only 4× | +59.5% [+0.404, +1.071] |
| ChatGPT-only 4× | +28.1% [+0.139, +0.294] |
| ramp up 8× | +83.5% [+1.121, +1.866] |
| ramp down 0.25× | +16.6% [+0.004, +0.076] |

(HYBRID_VERDICT.txt)

Point MAE (mUSD) for a stronger-looking unofficial hybrid, H[LSTM+AdaptiveEWMA], compared with EWMA (HYBRID_metrics.csv; these are point values, not a pre-registered CI test): stable 0.569 vs 0.842; 4× 1.585 vs 1.533; 8× 3.402 vs 3.069; 16× 7.593 vs 6.140. So even this variant is worse on the large jumps.

A deliberately wrong “naive” product (LSTM × LogEWMA of the raw ratio) is much worse, e.g. 64.73 vs official hybrid 6.32 vs LogEWMA 3.36 mUSD on 8×, and 322.26 vs 14.31 vs 6.73 on 16×. It could not be chosen as the best hybrid. (HYBRID_VERDICT.txt)

**Verdict: FAIL.**

### 5.4 TCN vs EWMA (MAIN)

Official method: validation-selected TCN, no shock augmentation. Chosen config: channels 16, window 20, learning rate 0.001, direct head, dilations 1,2,4,8, receptive field 31, kernel 3, 3,297 parameters, 20 epochs, validation cost-MAE 0.000705. Frozen before test. LSTM baseline was not re-tuned. TCN-shockAug is reported only. (TCN_prereg.txt; TCN_VERDICT.txt)

Pass rule: (a) stable MAE lower than EWMA, CI entirely below 0; (b) on every shock, not significantly worse than EWMA. (TCN_prereg.txt)

| Setting | TCN vs EWMA | TCN-shockAug vs EWMA (exploratory) |
|---|---|---|
| Stable | **−37.3%** [−0.395, −0.244]; MAE 0.528 vs 0.842 | −18.3% [−0.210, −0.103] |
| 2× | +120.5% [+0.773, +1.105] | −2.2% (CI includes 0) |
| 4× | +208.5% [+2.682, +3.808] | +0.3% (CI includes 0) |
| 8× | +263.1% [+6.750, +9.647] | +2.4% [+0.007, +0.148] |
| C drift | +89.1% [+1.086, +1.652] | −6.5% [−0.171, −0.033] |
| 0.5× cut | +307.8% [+0.500, +0.693] | +6.1% (CI includes 0) |
| 0.25× cut | +1056.3% [+0.868, +1.203] | +17.6% [+0.007, +0.029] |
| 16× | +318.0% [+16.51, +23.03] | +43.9% [+2.177, +3.283] |
| 0.1× cut | +3208.8% [+1.104, +1.521] | +38.7% [+0.009, +0.023] |
| revert 4× | +146.1% [+0.956, +1.988] | −5.7% (CI includes 0) |
| GPT-4-only 4× | +154.2% [+1.299, +2.393] | −6.5% [−0.128, −0.025] |
| ChatGPT-only 4× | +168.6% [+1.132, +1.401] | +4.9% (CI includes 0) |
| ramp up 8× | +211.9% [+2.980, +4.555] | −0.05% (CI includes 0) |
| ramp down 0.25× | +150.3% [+0.263, +0.449] | −0.7% (CI includes 0) |

(TCN_VERDICT.txt; TCN_bootstrap.csv; TCN_metrics.csv)

Stable-price MAEs in the same file: LSTM 0.514, TCN 0.528, EWMA 0.842, AdaptiveEWMA 0.887. The official TCN is close to the LSTM on stable prices, and then fails every shock test against EWMA.

**Verdict: FAIL** on rule (b), all 13 shock scenarios. (TCN_VERDICT.txt)

There is no TCN-without-current-input ablation in this MAIN upload. That remains open. (conversation / later plans; not a result)

### 5.5 Short reading of section 5

Learned calibrators (LSTM, GRU, TCN) are clearly more accurate when prices are steady, by about 37–42% versus EWMA or LogEWMA. Most of the LSTM’s stable gain is the current input length (LSTM_VERDICT.txt). They break, or fail to stay safe, after large or unseen synthetic shocks. Shock augmentation helps inside its training range and still fails at 16× and 0.1×. Putting EWMA on top of a frozen LSTM did not pass the safety rule. For price shocks, simple online calibration is the method that stayed safe in these tests.

---

## 6. Omega repair: recovery-metric flaw, fair clocks, EWMA retained

**Status: reported, not yet verified.** The text in this section is from the user-pasted “Project Omega scientific repair and validation” note (chat t180u, dated 30 November 2026). A matching package was not found on disk in this pass. I have not checked its CSVs or `LOCKED_PROTOCOL.md`. Where a figure also appears in the MAIN uploads above, that is noted.

**Decision in the pasted report.** Retain fixed per-model EWMA as the lightweight reference. Replace the ambiguous recovery score with two named clocks and a separate prediction-error metric. The log variant and both reset mechanisms failed the promotion rule. The contribution claimed there is an empirical explanation: why a fast estimator can still look slow in a routing experiment, and how that changes the conclusions. (t180u paste)

**The criticised score.** The archived recovery number finds the start of an overlapping 200-request mixed-model absolute log-error window below (that policy’s own pre-shock mean × 1.1 + 0.01). The threshold is affected by workload noise and by each policy’s pre-shock performance. GPT-4 also receives its first post-shock bill 130 global positions after the jump. (t180u paste)

The paste says all **30 MAEs** from an archive reproduction agreed within 1e-9 milli-USD, and all **25 finite recovery entries** agreed exactly. Source split described there: validation rows 700,000–849,999 and test rows 850,000–999,999 (zero-based); shock at 925,000; predict-before-update; the old experiment neither chose the logged model nor modelled delayed bills. (t180u paste)

Legacy global offsets in the paste, which match the MAIN recovery table in §5:

| Shock | Plain EWMA | Log-EWMA | Adaptive log (legacy) |
|---|---:|---:|---:|
| 8× | 4,876 | 4,869 | 63 |
| 0.5× | 148 | 985 | 971 |

(t180u paste; also LSTM_recovery.csv / UNSEEN_recovery.csv)

The paste says the 971 vs 148 contrast reproduces, but that the legacy AdaptiveEWMA was already in log space. On a **fair multiplier clock** (when the factor first entered a 5% multiplicative band), it entered after 7 ChatGPT and 14 GPT-4 updates, versus 29 updates for each model with fixed EWMA. The pooled error crossing and the multiplier tracking can rank the same methods in opposite order. (t180u paste; this 7 / 14 / 29 example is reported, not verified here. The paste’s surrounding sentence is about the 0.5× case.)

**What the paste concludes.**

- Separate estimator speed from prediction-error recovery. Keep the simple baseline.
- Raw vs log symmetry holds exactly only in a clean, unclipped, deterministic setup. Noise, clipping, and missing bills break it for real budgets.
- Most of the saved LSTM stable-price gain disappeared in an archived ablation of the current input-length feature. That part is consistent with the verified MAIN figure: LSTM −41.98% vs LSTM-noCurInput −7.48% (LSTM_VERDICT.txt). The paste also says a fresh non-neural comparator recovered much of the gain from current context and one lag. That comparator’s numbers were not in the paste and are not quoted here.
- Detector gains vary by trace slice and tuning. Only one traffic family supports the new chronological replay. A routing bridge used domains already inspected during research.
- CUSUM was tested as a comparison, failed the promotion rule, and is omitted from the final algorithm.
- Receipt-only updates cannot detect a cut for a model with no bills. Two worlds with the same observed bills have the same updates.
- The log challenger failed a validation gate and failed at least one practical constraint on later BurstGPT blocks. Those blocks are still BurstGPT, so they are not a globally unused family.
- A pacer is a soft controller. Forecast accuracy does not guarantee routing quality or a hard spend cap.
- The paste’s retained pseudocode is per-model EWMA on a clipped bill/forecast ratio, with α validated on source data. It mentions an α = 0.30 reference used for a specified shock objective in that repair. That does not automatically replace the thesis repository’s earlier η / α settings.
- Provisional M.Tech rating in the paste: **7/10**, as the author’s own research judgment, not an examiner grade.

**Claim sentence in the paste:** on the audited LLM workload replays, apparent recovery delay depended strongly on which model supplied bills and which recovery statistic was used. When the price shock could be observed, simple per-model EWMA offered a competitive recovery–accuracy trade-off. Alternative smoothing and reset rules failed to improve it reliably under the predeclared promotion rule. (t180u paste)

**How to use this.** Do not treat “adaptive EWMA is much faster” as a settled MAIN conclusion. That ranking came from the legacy recovery score. The safer wording, pending verification of the Omega files, is: simple per-model EWMA remains the reference; the interesting scientific point is that the old clock can make a fast estimator look slow.

---

## 7. Literature and novelty

**What is not new (method).** Budget pacing comes from online allocation (Balseiro et al., 2020) and is used for LLM routing in ParetoBandit (Taberner-Miller, 2026). Per-arm cost learning under a dual price is in Bandits with Knapsacks. EWMA is classical (Holt 1957/2004; Roberts 1959; Brown & Meyer 1961). A log-ratio cost head inside a fixed controller is in Qin et al. (ADP-HT, 2026). Trigg & Leach (1967) already described adaptive EWMA. Gardner (1985) even warned that adaptive parameters often did *not* improve general forecast accuracy. Do not claim that EWMA, adaptive EWMA, or budget pacing is a new algorithm, or that nobody has used EWMA in an LLM router. (paper.md §§1, 5 and references; evidence.md §5; LITERATURE.md §§5–7; lit_review_full.md §§1, 6)

**What can be claimed as measurement, among papers examined.**

1. A multi-month **real** OpenRouter price-history replay through a budget-paced router, with a calibrator-vs-none comparison at matched spend. ParetoBandit used a simulated price step. (LITERATURE.md §5, §7; paper.md)
2. Overspend under **domain shift** even when prices are fixed, with controller speed and calibration then separated at the same η. (paper.md §§3–4; LITERATURE.md had flagged this as a confound before the matched-step runs)
3. On BurstGPT, a pre-registered comparison of learned calibrators with simple smoothers under labelled synthetic shocks, including held-out shock shapes. That is an empirical test, not a new model. (LSTM / unseen / hybrid / TCN VERDICT files)
4. The Omega paste, if verified, would add a diagnosis of recovery measurement, not a new update rule. (t180u paste)

**Main novelty risks.**

- **BARouter** (Zu et al., WWW ’26) is still unread. The official abstract does not mention EWMA, LSTM, cost-ratio calibration, or price shocks, but the PDF has not been obtained. This is the main unread overlap risk. (paper.md §4.4 and references; lit_review_full.md §6; LITERATURE.md §8)
- ParetoBandit is the closest method paper (same architecture class, a price-change experiment, an explicit “first router under price changes” style claim). Difference must be real prices, the calibrator swap, and domain shift, not “first router under drift”. (LITERATURE.md §5)
- Qin et al. already isolate a cost head inside a fixed controller. Scout Before You Route and Price Reversal already show that cost prediction fails on unseen domains and that usage, not only list price, drives cost. (LITERATURE.md §5)
- Searches cannot prove a negative. (lit_review_full.md §6)

**Honest wording.** Algorithmic novelty: no. Scientific / empirical novelty: a bounded measurement study. LITERATURE.md’s older overall scores (method about 2/10, measurement about 5/10, paper about 4/10) were written before the matched-step η separation and before the BurstGPT MAIN calibrator tests. Treat them as historical review notes, not a current grade. (LITERATURE.md §7)

---

## 8. Limitations

From the official paper and evidence, plus the BurstGPT MAIN caveats:

- Five training seeds, one fixed split. Results do not show robustness to other splits. (paper.md §4.4)
- Budgets and the scale s use predicted costs of the held-out stream. A live service would not have those prompts in advance. (paper.md §4.4; evidence.md §5)
- The Oracle also uses true costs in s. Diagnostic only. (paper.md §4.4)
- Replay prices are OpenRouter defaults, not provider invoices, and windows were not pre-registered. (paper.md §4.4)
- Quality labels are archived. No live LLM calls. (paper.md §4.4)
- Matched-spend curves use only five budget points. A different estimator could move small effects. (paper.md §4.4; evidence.md §5)
- Apart from the guard and GSM8K, quality effects are below about one percentage point. The +0.6 pp average is not a general domain effect. (paper.md §§3.5, 4.4)
- Run 1 and run 2 are not bit-identical (617 / 13,000 overrun flags). (paper.md §4.3)
- Only one fast η, 0.08, was tested. (paper.md §4.3)
- Theorem 1 of the official thesis draft is retracted and is not claimed in the paper. The abstract on `main` may still need a separate approved edit. (evidence.md §5; VERIFICATION_REPORT.md)
- BurstGPT tests: estimated costs, synthetic shocks, one trace, two models, immediate bills, no quality labels, and a same-token counterfactual in the two-model router. (README_lstm; VERDICT files)
- Learned models saw the current input length; plain EWMA did not, except in the LSTM-noCurInput ablation. (README_lstm; LSTM_VERDICT.txt)
- BARouter unread. (paper.md §4.4)
- The Omega repair package is unverified in this summary. (t180u paste)

---

## 9. Open / pending experiments

Do not quote smoke-test verdicts as results.

1. **Adaptive-EWMA repairs** (`adaptive_repair/`). A Colab notebook is written. It compares plain per-model EWMA with pre-registered repairs (magnitude-aware adaptive, raw vs log, a minimum fast window, and a settings sweep), scored with fair per-model clocks. Official reference: plain EWMA, α chosen on stable validation only. Promotion needs (i) not significantly worse on stable MAE, (ii) first-500 post-shock WAPE improved by at least 5% relative, averaged over the listed shocks, (iii) no shock significantly worse. **MAIN has not been run in the files reviewed here.** Only a local QUICK / 10k-row smoke test exists, and the README says not to quote it. (README_adaptive)

2. **LightGBM budget controller** (`lgbm_controller/`). A notebook is written. It tests whether a LightGBM remaining-spend forecast (C3) improves quality at matched spend versus pacing + hard cap only (C2), without a higher overrun rate. All variants keep per-model EWMA (β = 0.10). Pass rule: C3 minus C2 matched-spend quality CI has lower bound ≥ 0, point estimate at least +0.50 pp, and overrun rates no higher than C2. Domain split is locked (every third domain alphabetically held out). **MAIN is pending.** A synthetic SMOKE / QUICK folder exists and is not a result. The README itself says “in progress” in the sense that the user still has to run MAIN and upload the zip. (README_lgbm)

3. **Fine-tuned quality predictor** (`finetune_predictor/`). A notebook is written and smoke-tested on CPU. It has **not** been run on a GPU. There are **no results**. It would replace ExtraTrees with DeBERTa-v3-small (or optional ModernBERT), leaving cost prediction, pacer, calibration, budgets, and seeds unchanged. Earlier predictor attempts, already measured: ET100_dombal −0.05 pp [−0.35, +0.25]; MiniLM+ET100 −0.93 pp [−1.01, −0.85]. A local strict sanity check failed on this box because of embedding-cache mismatch; a Colab pass is expected but not verified. (README_ft)

4. **Fresh-data confirmation.** Still open. All BurstGPT work so far is one trace family. The Omega paste says later blocks are still BurstGPT and cannot be certified as a globally unused set. Real provider invoices are also still missing. A TCN input-length ablation, like the LSTM one, has not been run. (t180u paste; README_tcn; this summary)

5. **Repo status, not an experiment.** Review fixes and the headline evidence package were local and unpushed as of VERIFICATION_REPORT.md (written about 00:40 IST, 30 November 2026). No GitHub credential was available in that review. Four of eight dataset checksums drifted under current pandas/pyarrow. (VERIFICATION_REPORT.md)

---

## 10. Examiner Q&A (short)

Answers use the current official results unless a source says otherwise. EXAMINER.md is older than the 5-seed matched-step runs; several of its open questions were later tested.

**1. Is the method new?** No. It is a known mix: a budget pacer plus optional per-model receipt calibration. The contribution is the measurement. (paper.md §5; LITERATURE.md §7)

**2. Why not just refresh the public price table?** Use the current table when it is known. The historical replay still leaves output-length and workload error. A private or unobserved effective price still needs an observable signal (a bill, a feed, or an explicit probe). (t180u paste, reported; paper.md §4.4)

**3. Was the old “ADP-HT caps spend at 1.12×” result just a faster pacer?** Mostly the faster pacer. None@tuned overran 24.6–42.8%. None@0.08 cut that to 2.2–4.0% (−28.9 pp). LogRatio at the slow tuned speed did not cap spend (−7.3 pp, interval includes 0). At the same fast speed, calibration still removed the 2.37× GSM8K tail and slightly reduced overruns. (paper.md §§3.3–3.4, 4.1; VERIFICATION_REPORT.md)

**4. Does calibration improve quality?** Not as a general effect. Average matched-spend gain is about +0.6 pp, but +8.35 / +8.79 pp on GSM8K and about 0 on the other 12 domains. A domain bootstrap in run 1 includes 0. Do not say “calibration improves quality” as a blanket claim. (paper.md §3.5; EXAMINER.md wording list, still good advice)

**5. Is overspend caused by price drift?** No. Stationary already overran 24.6%. W2 had the mildest drift and the highest overrun rate. An earlier in-domain run with real prices did not overrun. The main risk in this study was domain shift plus a slow validation-tuned pacer. (evidence.md §4; paper.md §4.1; VERIFICATION_REPORT.md)

**6. If the cost predictor is the problem, why does the Oracle still overrun at the tuned speed?** Because the pacer is also too slow. Oracle@tuned still overran about 20–23%. The W3 GSM8K budget was achievable once the speed was 0.08 (Oracle@0.08 about 0.996×). (evidence.md §§3.2–3.3; paper.md §3.4)

**7. Is the Oracle a clean upper bound?** No. It also uses true costs in the penalty scale. Diagnostic only. (paper.md §4.4; evidence.md §5)

**8. Did you show quality equivalence?** No. The claim is “no large or general gain”, not “proved equal”. Even perfect costs added only about 0.9–1.0 pp at the slow step. (paper.md §3.5)

**9. Why not a hard budget cap?** A hard guard had 0 overruns in 13,000 runs, but cost 3.97 pp at matched spend for None@tuned, and 1.76 pp even on top of LogRatio@0.08. It is safe and costly. (paper.md §3.6)

**10. Will a better quality predictor fix this?** Not in the tests so far. Domain-balanced ExtraTrees: no detectable gain. MiniLM: worse. A fine-tuned encoder has been written but not run. (paper.md §3.6; README_ft)

**11. Should you replace EWMA with an LSTM or TCN?** Not on the MAIN BurstGPT evidence. They win on stable estimated costs (about 37–42%), then fail the shock safety rules. Shock augmentation and LSTM+EWMA hybrids also failed their pre-registered rules. (LSTM / UNSEEN / HYBRID / TCN VERDICT files)

**12. Is adaptive EWMA clearly faster?** Only under the notebook’s old recovery score (e.g. 63 vs 4,876 requests on 8×). The Omega paste, unverified, says that score is misleading and that fair per-model clocks can reverse the ranking. Until those files are checked, keep plain per-model EWMA as the reference. (LSTM_recovery.csv; t180u paste)

**13. Can a receipt-only method detect a price cut with no bills?** No. If a model produces no bills, a bill-based update cannot move. (t180u paste, reported; README_adaptive)

**14. What about BARouter?** Unread. List it as possibly related work. Do not claim worldwide uniqueness. (paper.md references; lit_review_full.md §6)

**15. Are you ready to defend?** Defend the bounded empirical claim: in these traces, controller speed did most budget control; receipt calibration was a cheap tail-safety layer, with a quality gain concentrated on GSM8K; learned calibrators were not safe under the tested shocks. Reserve broad transfer, invoices, new traffic families, and method novelty for new evidence. (paper.md §5; VERIFICATION_REPORT.md; t180u paste)

---

*End of summary. Official title unchanged. No official file was modified.*
