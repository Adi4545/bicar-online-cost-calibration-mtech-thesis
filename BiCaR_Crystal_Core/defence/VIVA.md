# BiCaR study guide and viva defence

**Core result to defend.** The replays measure the incremental value of learning a selected model’s billing error when budget pacing is already active. In stationary X4v2 replays, the average quality changes were close to zero and the planned equivalence tests were inconclusive. Under simulated tariff changes, the two held-out-domain benchmark families moved in opposite directions. The separate fixed-quality, fixed-gain experiment shows why the contribution should remain a scoped empirical study.

## Level 1 · Tell the story without equations

You have ten cents for five requests and a choice of two models. Model A is cheaper. Model B is often better, but its answers cost more than your forecast. Each time you pay more than the average target, you make expensive choices harder to justify. You can also use B’s receipts to revise B’s future price estimate. These are different operations. The first changes how much spending matters for every model. The second changes the estimate for a particular model.

Your research asks whether the second operation improves answer quality **at comparable total spending** after the first operation is already in place. In the actual study both policies route the same requests in the same order. The budget controller sees its own selected-model bill. The evaluator can use benchmark labels to score the route afterwards.

## Level 2 · Solve the five requests by hand

This is a synthetic teaching example verified against the implementation. It uses cents throughout, with the reserve rule disabled so the scoring and feedback are visible. Model A’s predicted quality is always 0.50. Model B’s predicted scores are 0.85, 0.75, 0.91, 0.74 and 0.62. The predicted bills are 1¢ and 2¢. The realized bills are 1¢ and 3.456¢. For this example, the recorded quality equals the predicted quality. In the real experiments, they are separate quantities.

The target per request is 10¢ ÷ 5 = 2¢. Start with a spending penalty of 0.18 quality units per cent. The score is predicted quality minus the current penalty times the predicted bill. The penalty increases by 0.08 × (3.456 − 2) ÷ 2² = 0.02912 after a B call and decreases by 0.08 × (1 − 2) ÷ 2² = −0.02000 after an A call. The real implementation clips the penalty to its allowed range.

**Request 1.** A scores 0.50 − 0.18 × 1 = 0.32. B scores 0.85 − 0.18 × 2 = 0.49. Both policies choose B and receive its 3.456¢ bill. Both raise the global penalty to 0.20912.

**Receipt update.** The per-model policy also records B’s log error, log(3.456 ÷ 2) = log(1.728). After one observation its correction factor is exp(log(1.728) ÷ 3) = 1.2, so B’s prediction becomes 2.4¢. The denominator includes two units of shrinkage toward a multiplier of one. A has no new receipt.

**Request 2.** A scores 0.50 − 0.20912 = 0.29088. B still scores 0.75 − 0.20912 × 2 = 0.33176 without receipt correction. With correction, B scores 0.75 − 0.20912 × 2.4 = 0.248112. The baseline chooses B and increases its penalty to 0.23824. The receipt policy picks A, pays 1¢ and lowers its penalty to 0.18912.

**Request 3.** Both choose B. For the receipt policy, A scores 0.31088 and B scores 0.91 − 0.18912 × 2.4 = 0.456112. This illustrates a useful distinction. The corrected estimate is closer to the actual bill, but it does not change the chosen model on this request. The second B receipt updates B’s correction to 2 × exp(1.95 log(1.728) ÷ 3.95) ≈ 2.6200¢.

| Request | B predicted quality | Pacing only λ | Pacing only choice | Receipt policy λ | Receipt policy B bill estimate | Receipt policy choice |
|---:|---:|---:|---|---:|---:|---|
| 1 | 0.85 | 0.18000 | B | 0.18000 | 2.0000¢ | B |
| 2 | 0.75 | 0.20912 | B | 0.20912 | 2.4000¢ | A |
| 3 | 0.91 | 0.23824 | B | 0.18912 | 2.4000¢ | B |
| 4 | 0.74 | 0.26736 | A | 0.21824 | 2.6200¢ | A |
| 5 | 0.62 | 0.24736 | A | 0.19824 | 2.6200¢ | A |

The baseline scores (0.85 + 0.75 + 0.91 + 0.50 + 0.50) ÷ 5 = **0.702** at **12.368¢**. The receipt policy scores (0.85 + 0.50 + 0.91 + 0.50 + 0.50) ÷ 5 = **0.652** at **9.912¢**. The higher score came with extra spending. Use a common realized-spend interval across several target budgets to assess allocation quality. At a fixed target, these two runs also show how to report operational overrun.

## Level 3 · Connect each paper to the problem

| Read | Focus | What I should be able to explain |
|---|---|---|
| CARROT, §2.3 | Predict quality and cost, then choose a model | The quality–cost scoring idea is established. My experiment tests incremental use of selected-model receipts in finite-budget replay. [Paper](https://arxiv.org/html/2502.03261v2) |
| ParetoBandit, §§3.2, 4.3 and Appendix B | Spending feedback, price drift, and absorption of systematic errors | Pacing already addresses some errors. I need a pacing-on comparator and a clear definition of information available to each policy. [Paper](https://arxiv.org/html/2604.00136v2) |
| Smart “Predict, then Optimize,” introduction | Prediction error and decision error | A model can predict bills better and still make the same decisions, or make different decisions that reduce quality. [Paper](https://arxiv.org/abs/1710.08005) |
| EquiRouter, §4.3 | Decision-aware candidate ranking and predicted affordability | Ranking-focused routers provide nearby precedent. The BiCaR question concerns billing updates across a workload and the budget feedback loop. [Paper](https://arxiv.org/abs/2602.03478) |
| Pathwise-Budgeted LLM Routing, §§3.2–3.3 | Post-call bills, conservative cost estimates and stopping | Its overshooting call is charged before stopping. X5v2 checks the realized bill before allowing the call, which gives the simulation different information. [Paper](https://arxiv.org/abs/2611.05835) |

## Level 4 · Read and defend the real experiment

- **Data availability.** Cached benchmark matrices contain prompts and outcomes for candidate models. Replay lets the evaluator score whichever action was selected. Only the selected model’s previous bills enter deployed receipt learning. Outcome labels evaluate quality and are absent from that online update.
- **Costs and budgets.** X4v2 chooses a budget grid from cost estimates across the held-out prompt batch. This requires the batch to be known in advance. Tariff-shift conditions modify recorded costs by model across the test batch. These counterfactual conditions do not measure recovery speed after a live midstream incident.
- **Fair isolation.** X4v2 tunes controller gain separately for each calibrated or uncalibrated policy, so the comparison answers which whole recipe performed better. The fixed-quality study fixes the predictor and compares calibration on/off at each fixed gain, then asks how the incremental effect changes from fast to slow pacing. Read them as different tests.
- **Stationary traffic.** Under the X4v2 analysis, adding EWMA to the tuned recipe changes mean quality by **+0.0625 percentage points on held-out domains** and **−0.0701 within-domain**, each across 14 supported domains. The prespecified ±0.25-point equivalence tests did not pass (p ≈ 0.101 and 0.260). The estimates sit near zero. The evidence leaves practically relevant differences unresolved.
- **Simulated tariff shift on held-out domains.** The family means were **+5.56 pp** on LLMRouterBench and **−0.45 pp** on xRouteBench. The pooled +2.13 pp was heavily driven by the *kandk* result of about +33.4 pp. Removing that domain changes the pooled mean to about −0.28 pp. Use this diagnostic to understand heterogeneity. Keep the domain in the prespecified estimate.
- **Simulated tariff shift within domains.** Both families had positive means, about **+4.18 pp** on LLMRouterBench and **+1.14 pp** on xRouteBench. The combined result was **+2.44 pp** across 14 supported domains. This is encouraging for the tested within-domain scenario and still measures the effect of separately tuned recipes, with only two benchmark families.
- **Fixed-quality follow-up.** The original WinoGrande predictor reversal disappeared when both cost-predictor routes were tested under the controlled design. On the external DARS DROP panel, Ridge minus boosting for the change in EWMA’s benefit was +0.349 pp, with a passage-resampled 95% interval from −0.905 to +0.872. These are interaction estimates, so a negative value says the incremental receipt benefit fell when pacing slowed. Direct EWMA performance might still be positive.
- **Same-state versus separate trajectories.** Comparing two score functions at identical budget and eligibility diagnoses local switches. A policy can alter its running reserve even when that diagnostic logs no switches. The local executable counterexample gives mean quality 0.725 versus 0.900 and total cost 0.2375 versus 0.795 with zero recorded same-state switches. Check realized action histories when making any statement about entire trajectories.

[Committed X4v2 table](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/234d3962b448505807f640ef05938154710f8e12/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/x4_v2_summary.json) · [Fixed-quality follow-up](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/d40d456f5774bafe9fbe867e8ad410fb97dc75fd/reconfirm/DECISION.md)

## Examiner interruptions

| Question | Short answer | Technical follow-up or evidence |
|---|---|---|
| What exactly is your contribution? | I measured whether model-specific bill learning improves a router that already reacts to actual spending. I identified where the benefit changes and where evidence is inconclusive. | Show the treatment and comparator, common observed spend and the two-family shift results. State your own verified contributions and disclose assistance according to your institution. |
| Why isn’t better billing accuracy sufficient? | Routing changes only when a predicted cost adjustment changes a choice or future policy state. A smaller forecast error can leave choices unchanged. | Use requests 2 and 3. At a frozen eligible set, a challenger must close the score gap, with consistent treatment of ties. |
| Did the proposed method win? | Results varied by regime. The held-out tariff-shift families disagreed, and the stationary equivalence tests were inconclusive. | Give +5.56 and −0.45 pp and report the arithmetic sensitivity to *kandk*. Two families provide a limited basis for generalizing. |
| Can I say the stationary policies are equivalent? | The point estimates were small. The data did not establish equivalence within ±0.25 pp. | A two one-sided test must reject both effects at or beyond the margin. Failure leaves at least one practically meaningful direction open. Statistical nonsignificance has a different meaning. |
| What is the fairest cost comparison? | Compare quality over the overlap of realized-spend ranges, then report overruns separately at the same nominal target. | Compare the curves with identical units, support, splits, and interpolation. An unsupported pair has no matched-spend estimate. A higher quality at a higher bill is evidence about a different trade-off. |
| Why is X4v2 a recipe comparison? | The two recipes can pick different pacing gains in validation, even with one quality predictor. | Explain the independently tuned gain. Point to the fixed-gain comparison for the narrower question and acknowledge its uncertainty. |
| Can the router guarantee it stays within budget? | Pacing and reserves can reduce spending risk. An unconditional cap requires a known enforceable maximum charge before admitting a call. | X5v2’s stored hard-stop result checks the future realized bill and excludes an unaffordable call before charging. A real bill can arrive after the cost is incurred. |
| Is the amendment an independent external test? | It is a documented revised analysis on the two benchmark families with added domains and improved design. | Previously analyzed data overlap the amendment, so report it as an amended evaluation. Independent numerical reproduction answers a separate question from external generalization. |
| Can receipt feedback detect a price cut on a model the router never selects? | Two possible price histories can give the router identical bills on the models it selects. A tariff update or a new observation would supply different information. | Explain the two-world construction. A targeted cut injected on a model is different from showing that it was never selected. |
| What would make you change your conclusion? | Independent supported workloads with a fair fixed-gain comparison, a consistent practically meaningful effect, and compatible spend-risk outcomes would justify stronger language. | Select the protocol before outcomes. Report benchmark-level effects and relevant failure cases even if those differ from the pooled mean. |
| Is reproducibility complete? | We can verify the committed curve aggregation, execute routing counterexamples, and reproduce selected separate replays. Full amended raw-data regeneration has an access and portability gap. | Show the verification log and exact input hashes. Explain which check starts from result CSVs and which begins from ordinary replay inputs. |

## Present it at three lengths

**One sentence.** I tested whether a budgeted language-model router benefits from learning each selected model’s billing error after it already adjusts routes based on overall spending.

**Thirty seconds.** I compared routing policies on identical benchmark workloads, with and without learning model-specific billing errors. Both policies used actual spending to pace future calls. I compared quality at the same realized spending and examined overspending separately. The stationary effects were small and equivalence was inconclusive. Under simulated tariff changes, results depended strongly on the workload. That bounds what we can claim about the value of extra billing feedback.

**Two minutes.** Before it sends a request, a router predicts how well each model would answer and what the call might cost. It uses a spending penalty to decide whether an expected quality gain is worth the extra bill. If a bill arrives above target, the budget controller raises that penalty. The policy I test also adjusts the future estimate for the model responsible for the bill. I measure whether this extra feedback helps after budget pacing is already active.

We replay the policies on recorded outcomes so each sees the same requests. I compare answer quality only over overlapping actual spending and report overspending at fixed budget targets separately. In stationary conditions the X4v2 estimates were close to zero, but too uncertain to establish equivalence within a quarter of a percentage point. Under the simulated tariff change with held-out domains, the families went in opposite directions and the pooled positive result depended heavily on one domain. The more controlled follow-up also failed to establish a reliable rule for choosing a cost predictor. My contribution is the evidence about when the extra feedback is useful or uncertain, and the experimental distinctions needed to measure that honestly.

**Five-minute outline.** Spend 45 seconds on the five-request problem and what is known before dispatch. Spend one minute on the score and two feedback updates. Spend one minute on replay, matched spending and the fixed-policy distinction. Spend one minute explaining the core table, the equivalence margin and the dominant domain. Use the final 75 seconds on the practical scope, the budget limitation, the strongest published comparison and the remaining reproducibility boundary.

## Closed-book self-test

1. Recalculate Model B’s request-2 score before and after its estimate changes to 2.4¢.
2. Explain one scenario where a corrected absolute bill leaves the score ordering unchanged.
3. Explain why comparing costs over the common realized-spend interval does not by itself establish a worst-case budget bound.
4. Given +0.50 pp with fast gain and +0.20 pp with slow gain, calculate how slowing changes the benefit of EWMA.
5. Explain how near-zero stationary estimates and failed equivalence can both be true.
6. Distinguish frozen-state and rollout switch measurements.
7. Explain why X5v2’s stop cannot be invoked as a deployment guarantee.
8. Explain why a distinct seed or more replayed requests does not supply a new benchmark family.

**Answers.** (1) 0.33176 and 0.248112. (2) With fixed eligibility and penalty, adding the same amount to every model’s estimate shifts scores equally. (3) An average curve can hide individual overruns, and the budget target is different from a known pre-dispatch upper bound on each call. (4) −0.30 pp, with EWMA still beneficial under slow gain in the example. (5) The estimate is a center. Equivalence needs sufficiently precise evidence to exclude effects outside a justified margin. (6) Frozen-state switches compare candidate decisions holding the state fixed. Separate rollouts can visit different states and produce different outcomes. (7) It reads the selected model’s true bill before deciding whether to dispatch and charge. (8) More seeds repeat the benchmark population and often reuse requests and fitted data.

Candidate readiness can be assessed by solving the example from a blank page, explaining the evidence without memorized wording, and regenerating or tracing one central comparison. The written guide alone does not assess the candidate’s understanding.

## Read one real X4v2 result

For LLMRouterBench BBH, held-out stationary, seed 404, budget fraction .20, the no-correction recipe spent about $0.000078532 per request and scored 0.679310. EWMA spent about $0.000078682 per request and scored 0.693103. This is one nominal-target pair. The budgets are almost identical after billing, and we still use the curves rather than calling the raw score gap an exact same-spend comparison.

The five budget settings leave a shared spend interval of approximately $0.000047717 to $0.000188588 per request. Linearly interpolate both quality curves on that range and average by dollar. Exact integration gives 72.5919 quality points for no correction and 73.0094 for EWMA, a **+0.4175 pp effect for this domain and seed**. The repository's 201-point grid gives **+0.4035 pp** on the same pair. Neither value is the overall experiment. The final table first aggregates matched seeds to a domain estimate, then compares domain and benchmark averages. Other domains and seeds contribute other signs. [The checked result table](../verification/CLAIMS_AND_RESULTS.md)
