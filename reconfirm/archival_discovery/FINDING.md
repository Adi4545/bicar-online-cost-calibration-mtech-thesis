# When does budget pacing change the value of learning each model’s bill?

**Scientific decision memo · 27 November 2026 · exploratory analysis of frozen BiCaR v4 outputs**

A bill serves two purposes in this router. Its amount tells the budget controller whether to slow spending. Its model identity lets a per-model moving average update the estimated price of choosing that model again. Both comparison policies see what they spent. This makes the incremental value of the second use a precise M.Tech research question.

## What the archive establishes

On observed workloads with original prices, reducing the fixed pacing gain from 0.020 to 0.005 changed the incremental quality value of per-model receipt correction in opposite directions across benchmarks. Interactions below are quality percentage points at matched mean spending. Positive means slowing the pacer increased the measured value of switching receipt correction on.

| Archived benchmark | Configurations | EWMA gain at 0.020 | EWMA gain at 0.005 | Difference | Difference with Ridge | Difference with histogram gradient boosting |
|---|---:|---:|---:|---:|---:|---:|
| LLMRouterBench Frontier | 9 | +0.276 | −0.018 | −0.294 | −0.261 | −0.327 |
| LLMRouterBench WinoGrande | 2 | +0.327 | +0.535 | +0.207 | +0.727 | −0.312 |
| R2-Bench RouterArena | 11 | +0.022 | +0.014 | −0.008 | −0.060 | +0.044 |
| RouterBench 0-shot | 10 | +0.100 | +0.448 | +0.348 | +0.742 | −0.046 |
| SPROUT o3-mini | 10 | +0.160 | +0.036 | −0.124 | −0.169 | −0.079 |
| xRouteBench MemoryTS | 7 | +0.024 | −0.005 | −0.029 | −0.068 | +0.010 |

The equal-benchmark average interaction was +0.017 pp. Restricting each comparison to the central half of its shared spending interval gave −0.024 pp. Both summaries would hide the opposing results. Giving each configuration equal weight gave −0.006 pp. Averaging the two LLMRouterBench subsets together first gave +0.029 pp. Dropping one benchmark at a time gave a range of −0.050 to +0.079 pp.

Frontier and SPROUT had a negative mean interaction with either predictor family. The positive means on WinoGrande and RouterBench were concentrated in Ridge. WinoGrande contained only two configurations, and its boosting result was negative. The WinoGrande Ridge interaction remained +0.777 pp in the middle half of the spending interval, versus −0.593 pp for boosting. RouterBench's Ridge result remained +0.608 pp in that sensitivity, while boosting was essentially flat (−0.004 pp). A secondary comparison replacing the fixed slow pacer with the archived horizon-scaled pacer retained the same aggregate interaction signs on these four benchmarks. The comparisons share data and the sensitivity checks establish arithmetic robustness only.

## What was calculated

The input was the frozen factorial evaluation CSV from commit 9514d5718ee8f2183dbeaf638c6b96a957873d8b. Its SHA-256 is e56c0a9e3a8fa94389317d43f1187fd68fed761bb83ec02653e2bad06b60a760. The source code selects the model before reading the observed cost and quality. In both fixed-gain policies the selected bill updates the budget penalty. Only the EWMA policy also learns a per-model log cost correction. The archive's NoGuard label disables the additional TrainP99 adjustment. The ordinary reserve and affordability logic is shared.

Selection was retrospective. I used all 49 non-tight source configurations whose regime was ID or leave-one-domain-out without an imposed price change. Each configuration is a combination of benchmark, suite, regime, domain, split and horizon. Each supplied five budget settings, two predictor families, two fixed controller gains and EWMA on/off. No outcome-dependent shock arm, probe, oracle or new model output enters the calculation. Named benchmark panels and replay configurations are dependent and provide no count of independent replications.

For each configuration I took the common realized-spend interval across all eight policy curves. Within each curve I connected adjacent average quality and average spend observations by straight lines. I integrated these curves over the identical interval and divided by its width. This gives an equal weight per dollar of the shared interval and avoids extrapolation. For each speed the receipt effect is quality with EWMA minus quality with static per-model estimates. The interaction is the slower-speed effect minus the faster-speed effect. Positive means calibration became more valuable relative to its own baseline. It does not by itself indicate a positive quality effect. The median eight-policy overlap covered 91.7% of the combined spend range and the smallest covered 48.4% for the fixed-gain comparison.

Every archived configuration meeting these rules had common support. A second integration using SciPy quadrature agreed with all 196 full-interval predictor-specific contrasts (two pacer comparisons) to within 0.00000001 pp. Rounded CSV inputs, interpolation, heterogeneous benchmark quality scales and split exposure limit interpretation. Matching mean spend does not enforce the same spend on every trajectory. The archived initialization used the legacy validation multiplier routine. The repaired version has not been rerun on these raw cohorts. Predictor-family changes can affect both quality and cost estimates, so a cross-family difference cannot isolate either component. There are no prompt-block uncertainties recoverable from these aggregates. All observed relationships are descriptive.

Data and source code:
- https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/9514d5718ee8f2183dbeaf638c6b96a957873d8b/omega_inf_v4/results/factorial_2x3_eval.csv
- https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/9514d5718ee8f2183dbeaf638c6b96a957873d8b/omega_inf_v4/experiments/exp_controller_and_factorial.py
- https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/9514d5718ee8f2183dbeaf638c6b96a957873d8b/omega_inf_v4/src/controllers/horizon_pacing.py

## Novelty assessment

**Verified for this archive:** direction-changing interactions on common spending support. **Promising empirical originality:** quantifying how controller tuning changes the marginal value of selected-model receipt updates with frozen quality estimates within each comparison, and identifying where a benchmark average conceals a predictor-specific reversal. **Unverified:** generality, causal attribution to either predictor component, production savings, and absolute priority. Risk of novelty rejection is moderate to high if framed as an algorithm, or if independent validation fails. The standard EWMA, budget feedback, factorial difference and interpolation are all supporting tools.

CARROT already estimates query-specific cost and performance. ParetoBandit already compares pacing, forgetting and oracle recalibration under drift. Pathwise-Budgeted LLM Routing already combines learning uncertain call costs and adapting to realized spending under finite budgets. The related contextual-bandit literature formalized learning with selected-arm consumption feedback many years earlier. A targeted search in routing, budgeted allocation and cost-prediction work did not identify the specific fixed-quality receipt-by-pacing reversal measured here. That result cannot establish priority over all publications, implementations or dissertations.

- Somerstep et al., CARROT. https://arxiv.org/abs/2502.03261
- Taberner-Miller, ParetoBandit, especially §§3.3 and 4.3. https://arxiv.org/html/2604.00136v2
- Qin et al., Pathwise-Budgeted LLM Routing. https://arxiv.org/abs/2611.05835
- Agrawal, Devanur and Li, An efficient algorithm for contextual bandits with knapsacks. https://proceedings.mlr.press/v49/agrawal16.html

## One confirmation decision

Use one locked replay design on two previously unexposed benchmark families with compatible cached per-model outcomes and a documented cross-version exposure check. Freeze one strong source-only quality predictor across all arms. Cross the two source-trained cost predictors, the two fixed speeds and per-model receipt updates on/off. Use the repaired development-only initialization, identical reserve logic, natural prices, one fixed horizon, three spend targets set on source validation and two paired workload orders. That is at most 96 policy trajectories (2 families × 2 cost predictors × 2 speeds × 2 correction settings × 3 targets × 2 orders). Extra model or judge calls are unnecessary if eligible full-information caches exist. At 300 queries per trajectory this uses 28,800 cached routing decisions. Stage only after checking independent prompt coverage and the precision attainable for the chosen practical margin. Repeated draws cannot substitute for distinct prompt groups.

Measure the same interaction I for each benchmark and cost predictor. A specific falsifiable follow-up is whether I(Ridge-cost) − I(boosted-cost) remains positive after fixing quality prediction. Declare the direction, a practically meaningful size and a precision criterion before viewing either target's outcomes. A candidate size is 0.30 quality pp if that difference matters operationally; choose it independently of the observed contrasts. Report effects separately by family and a paired prompt-block interval that reruns the sequential controller on each resampled sequence. Use domain or source blocks wherever prompts share ancestry. Report realized spend, exceedance beyond 105% of target, missing support and differences at fixed nominal targets. Two families justify only scoped conclusions.

To explain a reversal without fitting another router, save each pre-call state and rescore the same prompt with the receipt correction on and off, with the same budget state, eligibility logic and tie rule. Log score-driven switches and eligibility-driven switches separately, including fallback. Evaluate outcomes offline. Separately compare complete policy trajectories. These answer different questions. Counterfactual per-model outcomes require a full benchmark matrix and are unavailable from selected-only production receipts alone.

Retain an independently supported predictor-specific claim only if the predeclared effect is material and consistent in both eligible families, with the predeclared uncertainty and budget-risk criteria satisfied. If it fails, report that result alongside the bounded archival comparison. If independent inputs cannot be established, close on the retrospective study. No new calibrator sweep, academic writing, or change of title is needed for this decision.

## Reproduce the number

The original input CSV is tracked in the repository. Historical experiment outputs are in [results](results/). The [controlled reconfirmation](../DECISION.md) reports how the predictor-specific hypothesis performed under a fixed quality predictor.

```bash
python reconfirm/archival_discovery/receipt_interaction.py omega_inf_v4/results/factorial_2x3_eval.csv /tmp/bicar_archival_discovery
```
